"""ExpW annotations, image-level splits, and CAST target views."""
import csv
from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


EXPW_TO_CAST = (5, 2, 1, 3, 4, 0, 6)


@dataclass(frozen=True)
class Face:
    image: str
    face_id: int
    box: tuple
    label: int


def read_annotations(path):
    by_image = {}
    seen = set()
    with Path(path).open(encoding='utf-8-sig') as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.split()
            if not fields or fields[0].startswith('#'):
                continue
            try:
                name, face_id, top, left, right, bottom, _, label = fields
                image_path = Path(name)
                face_id, label = int(face_id), int(label)
                if image_path.is_absolute() or '..' in image_path.parts:
                    raise ValueError('expected a relative image path')
                if not 0 <= label < len(EXPW_TO_CAST):
                    raise ValueError('expression label must be in [0, 6]')
                box = tuple(map(int, (left, top, right, bottom)))
            except ValueError as error:
                raise ValueError(f'{path}:{line_number}: {error}') from error
            name = image_path.as_posix()
            key = (name, face_id)
            if key in seen:
                raise ValueError(f'{path}:{line_number}: duplicate face {key}')
            seen.add(key)
            by_image.setdefault(name, []).append(Face(name, face_id, box, EXPW_TO_CAST[label]))
    return by_image


def prepare_splits(image_root, annotations, manifest_path, seed=1314):
    """Split usable original photographs, keeping their annotated faces together."""
    image_root = Path(image_root)
    if not image_root.is_dir():
        raise FileNotFoundError(f'ExpW image directory does not exist: {image_root}')
    by_image = read_annotations(annotations)
    valid, skipped = {}, []
    for name, faces in by_image.items():
        try:
            with Image.open(image_root / name) as image:
                image.load()
                width, height = image.size
        except (OSError, ValueError):
            skipped.extend((face, 'missing_or_unreadable_image') for face in faces)
            continue
        for face in faces:
            left, top, right, bottom = face.box
            box = (max(left, 0), max(top, 0), min(right, width), min(bottom, height))
            if box[0] >= box[2] or box[1] >= box[3]:
                skipped.append((face, 'empty_face_box'))
                continue
            valid.setdefault(name, []).append(Face(name, face.face_id, box, face.label))

    images = sorted(valid)
    if len(images) < 3:
        raise ValueError(f'ExpW needs at least three usable photographs; found {len(images)} in {image_root}')
    random.Random(seed).shuffle(images)
    holdout = max(1, len(images) // 10)
    phases = {
        'train': images[2 * holdout:],
        'val': images[:holdout],
        'test': images[holdout:2 * holdout],
    }
    splits = {phase: [face for name in names for face in valid[name]]
              for phase, names in phases.items()}
    with Path(manifest_path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(('split', 'image', 'face_id', 'left', 'top', 'right', 'bottom', 'cast_label', 'reason'))
        for phase, faces in splits.items():
            writer.writerows((phase, face.image, face.face_id, *face.box, face.label, '') for face in faces)
        writer.writerows(('skipped', face.image, face.face_id, *face.box, face.label, reason)
                         for face, reason in skipped)
    print(f'ExpW split seed={seed}; manifest={Path(manifest_path).resolve()}; skipped faces={len(skipped)}')
    for phase, faces in splits.items():
        counts = np.bincount([face.label for face in faces], minlength=len(EXPW_TO_CAST))
        print(f'ExpW {phase}: {len(phases[phase])} photographs, {len(faces)} faces, '
              f'CAST class counts: {counts.tolist()}')
    return splits


class ExpW(Dataset):
    def __init__(self, image_root, faces, transform, *, weak2_transform=None,
                 strong_transform=None, return_index=False):
        self.image_root = Path(image_root)
        self.faces = faces
        self.transform = transform
        self.weak2_transform = weak2_transform
        self.strong_transform = strong_transform
        self.return_index = return_index

    def __len__(self):
        return len(self.faces)

    def __getitem__(self, index):
        face = self.faces[index]
        with Image.open(self.image_root / face.image) as image:
            rgb = np.array(image.crop(face.box).convert('RGB'))
        views = [self.transform(rgb)]
        if self.weak2_transform is not None:
            views.append(self.weak2_transform(rgb))
        if self.strong_transform is not None:
            views.append(self.strong_transform(rgb))
        views.append(face.label)
        if self.return_index:
            views.append(index)
        return tuple(views)
