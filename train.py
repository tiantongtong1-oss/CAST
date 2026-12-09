import warnings
warnings.filterwarnings('ignore')
import argparse
import math
import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from sklearn.metrics import f1_score

import Networks
from dataset import RafDataSet, FER
from ema_utils import create_ema_teacher, select_dual_view_pseudo_labels, update_ema_teacher
from prototype_utils import FeatureHook, PrototypeBank, prototype_weight_for_epoch
from fused_knn import FusedKNNBank
from class_quota_rescue import plan_class_quota_rescue
from training_pseudo_label_audit import CLASS_NAMES, TrainingPseudoLabelAudit
from global_threshold import lambda_for_epoch, GlobalConfidenceMean, smooth_global_threshold
import image_utils as util
from randaugment import RandAugmentMC
# 总训练入口与调度器。串起数据、Source 预训练、EMA Teacher、
# 双视图伪标签、自适应阈值、KNN Reliability Rescue、Prototype Consistency、验证和测试

#随机种子
seed = 1314
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
random.seed(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


def _init_fn(worker_id):
    np.random.seed(seed + worker_id)

# 定义训练全部超参数
def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--data1', type=str, default='rafdb', help='source data')
    parser.add_argument('--data2', type=str, default='fer', help='target data')
    parser.add_argument('--source_path', type=str,
                        default='/workspace/ttt/code/test-upload-clean/datesets/raf-basic')
    parser.add_argument('--target_path', type=str,
                        default='/workspace/ttt/code/data/fer2013')
    parser.add_argument('-c', '--checkpoint', type=str, default=None, help='load model')
    parser.add_argument('--backbone', choices=Networks.BACKBONES, default='ir50')
    parser.add_argument('--ir50_weights', help='local face.evoLVe-compatible IR-50 backbone weights')
    parser.add_argument('--train_batch_size', type=int, help='training batch size per domain')
    parser.add_argument('--eval_batch_size', type=int, help='validation and feature extraction batch size')
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--workers', default=10, type=int)
    parser.add_argument('--pre_epochs', type=int, default=30,
                        help='source-domain pre-training epochs')
    parser.add_argument('--epochs', type=int, default=30,
                        help='target-domain self-training epochs')
    parser.add_argument('--w1', type=float, default=4.0,
                        help='alpha: classification loss weight')
    parser.add_argument('--w2', type=float, default=0.3,
                        help='beta: feature modulation loss weight')
    parser.add_argument('--w3', type=float, default=0.1,
                        help='gamma: classifier modulation loss weight')
    parser.add_argument('--phi', type=float, default=1.4,
                        help='legacy CAST threshold arg retained for CLI compatibility; '
                             'not used by the stable relative threshold')
    parser.add_argument('--ema_decay', type=float, default=0.999,
                        help='fixed EMA decay for teacher parameters and floating buffers')
    parser.add_argument('--threshold_lambda', type=float, default=None,
                        help='optional fixed lambda; overrides dynamic schedule')
    parser.add_argument('--lambda_start', type=float, default=0.9)
    parser.add_argument('--lambda_end', type=float, default=1.0)
    parser.add_argument('--lambda_ramp_epochs', type=int, default=None,
                        help='default: total target epochs; ramp is zero-based')

    # Prototype-consistency regularizer retained from v1/v2.
    parser.add_argument('--proto_weight', type=float, default=0.10,
                        help='maximum prototype-consistency loss weight')
    parser.add_argument('--proto_temperature', type=float, default=0.20,
                        help='temperature for prototype cosine logits')
    parser.add_argument('--proto_momentum', type=float, default=0.99,
                        help='EMA momentum of target class prototypes')
    parser.add_argument('--proto_source_anchor', type=float, default=0.50,
                        help='source-prototype fraction in the blended prototype')
    parser.add_argument('--proto_warmup_epochs', type=int, default=3,
                        help='epochs that only update prototype memory, without its loss')
    parser.add_argument('--proto_ramp_epochs', type=int, default=5,
                        help='epochs used to linearly ramp prototype loss to full weight')

    parser.add_argument('--rescue_warmup_epochs', type=int, default=3,
                        help='epoch index to enable shared Q90 radius fallback')
    parser.add_argument('--rescue_policy', choices=('original', 'class_quota'),
                        default='class_quota',
                        help='use original radius rescue or limit rescue by class and temporal agreement')
    parser.add_argument('--knn_support_threshold', type=float, default=0.7)
    parser.add_argument('--radius_prototype_decay', type=float, default=0.0,
                        help='distance decay for source radius prototypes (0 uses the class mean)')
    parser.add_argument('--source_grayscale_prob', type=float, default=0.0,
                        help='grayscale probability for labeled source images during target-stage training')
    parser.add_argument('--global_threshold_offset', type=float, default=0.0,
                        help='offset applied to the global confidence threshold after EMA smoothing')
    parser.add_argument('--rejected_consistency_weight', type=float, default=0.0,
                        help='cosine feature consistency weight for rejected target samples')
    args = parser.parse_args(argv)
    if not 0 <= args.knn_support_threshold <= 1:
        parser.error('knn_support_threshold must be in [0,1]')
    if not math.isfinite(args.radius_prototype_decay) or args.radius_prototype_decay < 0:
        parser.error('radius_prototype_decay must be finite and nonnegative')
    if not 0 <= args.source_grayscale_prob <= 1:
        parser.error('source_grayscale_prob must be in [0,1]')
    if not 0 <= args.global_threshold_offset <= 1:
        parser.error('global_threshold_offset must be in [0,1]')
    if not math.isfinite(args.rejected_consistency_weight) or args.rejected_consistency_weight < 0:
        parser.error('rejected_consistency_weight must be finite and nonnegative')
    if args.lambda_ramp_epochs is None:
        args.lambda_ramp_epochs = max(args.epochs, 1)
    try:
        lambda_for_epoch(0, args.lambda_ramp_epochs, args.lambda_start,
                         args.lambda_end, args.threshold_lambda)
    except ValueError as error:
        parser.error(str(error))
    if args.rescue_warmup_epochs < 0:
        parser.error('rescue_warmup_epochs must be nonnegative')
    if args.pre_epochs < 0 or args.epochs < 0:
        parser.error('epoch counts must be nonnegative')
    if args.train_batch_size is not None and args.train_batch_size < 2:
        parser.error('--train_batch_size must be at least 2')
    if args.eval_batch_size is not None and args.eval_batch_size < 1:
        parser.error('--eval_batch_size must be positive')
    if args.ir50_weights and (args.backbone != 'ir50' or args.checkpoint):
        parser.error('--ir50_weights requires --backbone ir50 and is mutually exclusive with --checkpoint')
    if args.pre_epochs == 0 and not args.checkpoint:
        parser.error('--pre_epochs 0 requires --checkpoint with pretrained model weights')
    return args


#图像预处理、数据增强生成 弱增强 weak、强增强 strong、测试预处理 test
def build_transforms(backbone='mobilenet_v2', *, weak_grayscale_prob=0.0):
    # 对图像的 RGB 三个通道做标准化
    if backbone == 'ir50':
        resize_size, crop_size = 128, Networks.IR50.input_size
        normalize = transforms.Normalize(mean=(0.5,) * 3, std=(0.5,) * 3)
    else:
        resize_size, crop_size = 256, 224
        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
    # 弱增强
    weak_start = [transforms.ToPILImage()]
    if weak_grayscale_prob > 0:
        # On an RGB PIL image, RandomGrayscale returns three identical channels.
        weak_start.append(transforms.RandomGrayscale(p=weak_grayscale_prob))
    weak = transforms.Compose(weak_start + [
        transforms.Resize((resize_size, resize_size)),
        transforms.RandomCrop(crop_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.RandomRotation(20)], p=0.5),
        transforms.ToTensor(),
        normalize,
    ])

    strong = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((resize_size, resize_size)),
        transforms.RandomCrop(crop_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.RandomRotation(20)], p=0.5),
        #强数据增强（随机选两种增强方式，强度为10 ）
        RandAugmentMC(n=2, m=10),
        transforms.ToTensor(),
        normalize,
    ])

    test = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((resize_size, resize_size)),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        normalize,
    ])
    return weak, strong, test

# 分类器调制损失，对分类器各类别权重计算两两 余弦相似度，约束分类器权重关系
def classifier_modulation_loss(model):
    weight = model.fc.weight
    norm = torch.norm(weight, dim=1, keepdim=True).clamp_min(1e-12)
    cosine = weight.mm(weight.t()) / norm.mm(norm.t())
    matrix = cosine - torch.eye(weight.size(0), device=weight.device)
    return torch.mean((matrix + 1.0) / 2.0)


def rejected_feature_consistency(backbone, weak_images, teacher_features, rejected_mask):
    """Match weak Student features to original EMA features for rejected targets."""
    rejected_images = weak_images[rejected_mask]
    if rejected_images.size(0) == 0:
        return teacher_features.new_zeros(())

    # Evaluate the auxiliary view without updating the backbone's BatchNorm statistics.
    was_training = backbone.training
    backbone.eval()
    try:
        student_features = backbone(rejected_images)
    finally:
        backbone.train(was_training)
    teacher_targets = teacher_features.detach()[rejected_mask]
    return (1.0 - F.cosine_similarity(student_features, teacher_targets, dim=1)).mean()


def calculate_target_thresholds(model, loader, class_num, threshold_lambda, feature_hook,
                                collect_augmented=False):
    """One shared tau from ALL target train samples, no agreement filtering."""
    stats = GlobalConfidenceMean()
    memory_features, memory_predictions, memory_ids = [], [], []
    augmented_predictions = []
    model.eval()
    with torch.no_grad():
        for original, augmented, _, sample_ids in loader:
            logits1, _ = model(original.cuda(non_blocking=True), None, None,
                               mode='test', task='target')
            original_features = feature_hook.output.detach().cpu()
            logits2, _ = model(augmented.cuda(non_blocking=True), None, None,
                               mode='test', task='target')
            memory_features.append(original_features)
            memory_predictions.append(F.softmax(logits1, dim=1).cpu())
            memory_ids.append(sample_ids.cpu())
            conf1 = F.softmax(logits1, dim=1).max(dim=1).values
            augmented_probs = F.softmax(logits2, dim=1)
            conf2 = augmented_probs.max(dim=1).values
            if collect_augmented:
                augmented_predictions.append(augmented_probs.cpu())
            scores = torch.cat((conf1, conf2), dim=0)
            if not torch.isfinite(scores).all():
                raise RuntimeError('Nonfinite target confidence during threshold scan')
            stats.add_batch(scores.double().sum().item(), scores.numel())
    threshold, mean = stats.threshold(threshold_lambda)
    # The existing selector indexes by class, so broadcast the SAME scalar.
    target_memory = (torch.cat(memory_features), torch.cat(memory_predictions), torch.cat(memory_ids))
    augmented_probs = torch.cat(augmented_predictions) if collect_augmented else None
    return torch.full((class_num,), threshold), mean, stats.count, target_memory, augmented_probs


def evaluate(model, loader, criterion, num_samples, epoch, split_name):
    # 在 FER val/test 上算 CE、accuracy 和 confusion matrix
    val_loss = 0.0
    iter_cnt = 0
    bingo_cnt = 0
    preds, labels = [], []

    model.eval()
    with torch.no_grad():
        for imgs, targets in loader:
            imgs = imgs.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)
            out, _ = model(imgs, targets, None, mode='test')
            loss = torch.mean(criterion(out, targets))
            val_loss += loss.item()
            iter_cnt += 1

            predicts = torch.argmax(out, dim=1)
            bingo_cnt += torch.eq(predicts, targets).sum().item()
            preds.append(predicts.cpu())
            labels.append(targets.cpu())

    avg_loss = val_loss / max(iter_cnt, 1)
    acc = float(bingo_cnt) / float(num_samples)
    print('[Epoch %d] Target %s accuracy: %.4f. Loss: %.3f' %
          (epoch, split_name, acc, avg_loss))
    if split_name == 'Test':
        recall, _ = util.make_confucion_matrix(preds, labels)
        macro_f1 = f1_score(torch.cat(labels), torch.cat(preds), labels=range(len(CLASS_NAMES)),
                            average='macro', zero_division=0)
        print('[Target Test] UAR: %.4f. Macro-F1: %.4f' % (np.mean(recall), macro_f1))
        print('[Target Test] Per-class recall:', ' '.join(
            f'{name}={value:.4f}' for name, value in zip(CLASS_NAMES, recall)
        ))
    return acc


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_val_acc, args,
                    teacher=None, prototype_bank=None, reliability_bank=None):
    # 保存 Student、optimizer、scheduler、epoch 等；
    # 目标阶段还可保存 EMA Teacher 和 PrototypeBank
    state = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'epoch': epoch,
        'best_val_acc': best_val_acc,
        'args': vars(args),
    }
    if teacher is not None:
        state['ema_teacher'] = teacher.state_dict()
    if prototype_bank is not None:
        state['prototype_bank'] = prototype_bank.state_dict()
    if reliability_bank is not None:
        state['reliability_bank'] = reliability_bank.state_dict()
    torch.save(state, path)


def initialize_source_prototypes(teacher, feature_hook, loader, prototype_bank):

    # 用 Teacher 在确定性的 RAF-DB source view 上抽特征，创建固定 源域原型

    teacher.eval()
    with torch.no_grad():
        for imgs, targets in loader:
            imgs = imgs.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)
            teacher(imgs, None, None, mode='test', task='source')
            prototype_bank.accumulate_source(feature_hook.output, targets)
    prototype_bank.finalize_source()


@torch.no_grad()
def refresh_source_prototypes(teacher, feature_hook, loader, prototype_bank, reliability_bank):
    """Refresh source prototypes and the class-balanced shared Q90 radius."""
    teacher.eval()
    device = next(teacher.parameters()).device
    source_features, source_labels = [], []
    prototype_bank.source_feature_sums.zero_()
    prototype_bank.source_counts.zero_()
    prototype_bank.source_initialized.zero_()
    prototype_bank.source_prototypes.zero_()
    for imgs, targets in loader:
        teacher(imgs.to(device), None, None, mode='test', task='source')
        features = feature_hook.output.detach()
        targets = targets.to(device)
        valid = torch.isfinite(features).all(dim=1) & (features.norm(dim=1) > 1e-8)
        valid &= (targets >= 0) & (targets < prototype_bank.num_classes)
        prototype_bank.accumulate_source(features[valid], targets[valid])
        source_features.append(features[valid].cpu())
        source_labels.append(targets[valid].cpu())
    prototype_bank.finalize_source()
    if not source_features:
        raise RuntimeError('Source memory loader is empty')
    reliability_bank.set_source_memory(torch.cat(source_features), torch.cat(source_labels))


def run_training():
    args = parse_args()
    model_path = os.path.join('./models', args.data1 + '_' + args.data2)
    os.makedirs(model_path, exist_ok=True)

    source_best_path = os.path.join(
        model_path,
        args.backbone + '_' + args.data1 + '_' + args.data2
        + '_globaltau_fusedknn_l2_classproto_emotionr_q85q85_trainaudit_source_best.pth'
    )
    use_class_quota = args.rescue_policy == 'class_quota'
    rescue_suffix = '_class_quota' if use_class_quota else ''
    target_best_path = os.path.join(
        model_path,
        args.backbone + '_' + args.data1 + '_' + args.data2
        + '_globaltau_fusedknn_l2_classproto_sharedq90_trainaudit'
        + rescue_suffix + '_target_best.pth'
    )

    print('---------------------------------------------------------------------------------------')
    print('EMA + Original/Augmented + Global Two-View Mean + Source/Target Soft Fusion KNN + Class Prototypes / Shared Q90 R: '
          '%s with source %s and target %s' %
          (args.backbone, args.data1, args.data2))
    print('alpha:%s beta:%s gamma:%s ema:%s fixed_lambda:%s dynamic_lambda:[%s -> %s] ramp_epochs:%s' %
          (args.w1, args.w2, args.w3, args.ema_decay, args.threshold_lambda,
           args.lambda_start, args.lambda_end, args.lambda_ramp_epochs))
    print('prototype weight:%s temp:%s momentum:%s source_anchor:%s warmup:%s ramp:%s' %
          (args.proto_weight, args.proto_temperature, args.proto_momentum,
           args.proto_source_anchor, args.proto_warmup_epochs, args.proto_ramp_epochs))
    print('半径补救：七类共享类别平衡 Q90 半径，候选须通过严格双域 kNN。')
    print('Radius rescue policy: %s' % args.rescue_policy)
    if args.epochs > 0:
        print('伪标签正确率在实际训练中统计，训练结束后输出最佳目标域验证轮次的三张表。')
    print('KNN fusion support threshold: %s' % args.knn_support_threshold)
    print('Radius prototype distance decay: %s' % args.radius_prototype_decay)
    print('Source grayscale probability (target stage): %s' % args.source_grayscale_prob)
    print('Global confidence threshold offset: %s' % args.global_threshold_offset)
    print('Rejected target feature consistency weight: %s' % args.rejected_consistency_weight)
    print('---------------------------------------------------------------------------------------')

    default_train_batch = 32 if args.backbone == 'ir50' else 128
    default_eval_batch = {'ir50': 32, 'resnet50': 100}.get(args.backbone, 128)
    train_batch = args.train_batch_size or default_train_batch
    test_batch = args.eval_batch_size or default_eval_batch

    weak_transform, strong_transform, test_transform = build_transforms(args.backbone)

    if args.data1 != 'rafdb' or args.data2 != 'fer':
        raise ValueError('This branch implements RAF-DB -> FER2013.')

    source_train = RafDataSet(
        args.source_path, phase='train', transform=weak_transform,
        strong_transform=None, basic_aug=False
    )
    source_prototype = RafDataSet(
        args.source_path, phase='train', transform=test_transform,
        strong_transform=None, basic_aug=False
    )

    target_train = FER(
        args.target_path, phase='train', transform=test_transform,
        weak2_transform=weak_transform, strong_transform=strong_transform,
        basic_aug=False, return_index=True
    )
    target_threshold = FER(
        args.target_path, phase='train', transform=test_transform,
        weak2_transform=weak_transform, strong_transform=None, basic_aug=False, return_index=True
    )
    target_val = FER(
        args.target_path, phase='val', transform=test_transform,
        strong_transform=None
    )
    target_test = FER(
        args.target_path, phase='test', transform=test_transform,
        strong_transform=None
    )

    if target_train.file_paths != target_threshold.file_paths:
        raise RuntimeError('Target memory and training IDs must have identical path ordering')

    class_num = 7

    if len(source_train) < 2:
        raise ValueError('Source training requires at least two images for batch normalization')
    train_loader_source = torch.utils.data.DataLoader(
        source_train, batch_size=train_batch, num_workers=args.workers,
        shuffle=True, pin_memory=True, worker_init_fn=_init_fn,
        drop_last=len(source_train) % train_batch == 1,
    )
    prototype_loader_source = torch.utils.data.DataLoader(
        source_prototype, batch_size=test_batch, num_workers=args.workers,
        shuffle=False, pin_memory=True, worker_init_fn=_init_fn,
    )
    train_loader_target = torch.utils.data.DataLoader(
        target_train, batch_size=train_batch, num_workers=args.workers,
        shuffle=True, pin_memory=True, worker_init_fn=_init_fn,
    )
    threshold_loader_target = torch.utils.data.DataLoader(
        target_threshold, batch_size=test_batch, num_workers=args.workers,
        shuffle=False, pin_memory=True, worker_init_fn=_init_fn,
    )
    val_loader_target = torch.utils.data.DataLoader(
        target_val, batch_size=test_batch, num_workers=args.workers,
        shuffle=False, pin_memory=True,
    )
    test_loader_target = torch.utils.data.DataLoader(
        target_test, batch_size=test_batch, num_workers=args.workers,
        shuffle=False, pin_memory=True,
    )
    # 输出分类 logits 和 source affinity loss
    model = Networks.Model(
        backbone=args.backbone, num_classes=class_num,
        pretrained=args.backbone != 'ir50' and not args.checkpoint,
    )
    if args.ir50_weights:
        print('Loading IR-50 backbone weights...', args.ir50_weights)
        weights = torch.load(args.ir50_weights, map_location='cpu', weights_only=True)
        weights = weights.get('state_dict', weights)
        torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(weights, 'module.')
        model.feature.load_state_dict(weights, strict=True)
    elif args.backbone == 'ir50' and not args.checkpoint:
        print('Initializing IR-50 from scratch.')
    model = model.cuda()
    # 训练组件初始化
    optimizer = torch.optim.Adam(model.parameters(), args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
    # 交叉熵损失
    criterion = torch.nn.CrossEntropyLoss(reduction='none')

    if args.checkpoint:
        print('Loading pretrained weights...', args.checkpoint)
        checkpoint = torch.load(args.checkpoint, map_location='cuda')
        model.load_state_dict(checkpoint['model'], strict=True)

    best_source_val_acc = -1.0
    for i in range(args.pre_epochs):
        model.train()
        train_loss1 = 0.0
        train_loss2 = 0.0
        train_loss3 = 0.0
        batch_count = 0
        bingo_cnt = 0
        sample_count = 0

        for imgs, targets in train_loader_source:
            imgs = imgs.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)
            # 清空梯度
            optimizer.zero_grad()
            output = model(imgs, targets, None, 'train', 'source')
            cls_loss = torch.mean(criterion(output[0], targets))
            aff_loss = output[1]
            weight_loss = classifier_modulation_loss(model)
            loss = cls_loss * args.w1 + aff_loss * args.w2 + weight_loss * args.w3
            # 反向传播
            loss.backward()
            # 更新参数
            optimizer.step()

            predicts = torch.argmax(output[0], dim=1)
            bingo_cnt += torch.eq(predicts, targets).sum().item()
            sample_count += targets.numel()
            train_loss1 += cls_loss.item()
            train_loss2 += aff_loss.item()
            train_loss3 += weight_loss.item()
            batch_count += 1
        # 更新学习率
        scheduler.step()
        train_acc = float(bingo_cnt) / max(sample_count, 1)
        print('[Source Epoch %d] Training accuracy: %.4f. Classification Loss: %.3f '
              'Affinity Loss: %.3f Weight Loss: %.3f LR: %.6f' %
              (i, train_acc,
               train_loss1 / max(batch_count, 1),
               train_loss2 / max(batch_count, 1),
               train_loss3 / max(batch_count, 1),
               optimizer.param_groups[0]['lr']))
        # 保存最佳的model
        val_acc = evaluate(
            model, val_loader_target, criterion, len(target_val), i, 'Validation'
        )
        if val_acc > best_source_val_acc:
            best_source_val_acc = val_acc
            save_checkpoint(source_best_path, model, optimizer, scheduler, i,
                            best_source_val_acc, args)
            print('best source-stage validation accuracy %.4f' % best_source_val_acc)
    # --checkpoint is weights initialization, not a full target-stage resume.
    if args.pre_epochs > 0:
        checkpoint = torch.load(source_best_path, map_location='cuda')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
    else:
        # Weights were loaded above; start target training with a fresh optimizer.
        source_best_path = args.checkpoint
        best_source_val_acc = evaluate(
            model, val_loader_target, criterion, len(target_val), -1, 'Validation'
        )

    # 构建 EMA 教师模型
    teacher = create_ema_teacher(model).cuda()

    # 一个特征钩子，挂到 teacher.feature 和 model.feature 上
    # 作用：在前向传播时自动截获骨干网络的输出特征 fea，不需要改模型代码。
    teacher_feature_hook = FeatureHook(teacher.feature)
    student_feature_hook = FeatureHook(model.feature)

    # 初始化原型库（存储每个类别的特征原型）
    prototype_bank = PrototypeBank(
        class_num,
        model.fc.in_features,
        momentum=args.proto_momentum,
        source_anchor=args.proto_source_anchor,  #锚点权重
    ).cuda()

    # 源域数据初始化原型
    initialize_source_prototypes(
        teacher, teacher_feature_hook, prototype_loader_source, prototype_bank
    )

    reliability_bank = FusedKNNBank(
        model.fc.in_features, class_num, args.knn_support_threshold,
        radius_prototype_decay=args.radius_prototype_decay,
    ).cuda()
    best_target_val_acc = -1.0
    best_pseudo_label_audit = None
    global_step = 0
    previous_global_threshold = None
    previous_agreed_labels = None

    if args.source_grayscale_prob > 0:
        source_train.transform, _, _ = build_transforms(
            args.backbone, weak_grayscale_prob=args.source_grayscale_prob,
        )

    for i in range(args.epochs):
        current_lambda = lambda_for_epoch(
            i, args.lambda_ramp_epochs, args.lambda_start,
            args.lambda_end, args.threshold_lambda,
        )
        thresholds, global_mean, threshold_sample_count, target_memory, augmented_probs = (
            calculate_target_thresholds(
                teacher, threshold_loader_target, class_num, current_lambda, teacher_feature_hook,
                collect_augmented=use_class_quota,
            )
        )
        raw_global_threshold = current_lambda * global_mean
        previous_global_threshold = smooth_global_threshold(
            raw_global_threshold, previous_global_threshold, momentum=0.8,
        )
        applied_threshold = min(previous_global_threshold + args.global_threshold_offset, 1.0)
        thresholds.fill_(applied_threshold)
        current_proto_weight = prototype_weight_for_epoch(
            i, args.proto_weight, args.proto_warmup_epochs, args.proto_ramp_epochs
        )
        refresh_source_prototypes(
            teacher, teacher_feature_hook, prototype_loader_source, prototype_bank, reliability_bank,
        )
        reliability_bank.set_target_memory(*target_memory)
        enable_radius = i >= args.rescue_warmup_epochs
        rescue_plan = None
        if use_class_quota:
            rescue_plan = plan_class_quota_rescue(
                target_memory, augmented_probs, thresholds, reliability_bank,
                previous_agreed_labels, enable_radius,
            )
            previous_agreed_labels = rescue_plan.agreed_labels_by_id
        del target_memory, augmented_probs
        print('[Target Epoch %d] Target_KNN_Memory: %d' %
              (i, reliability_bank.memory_ids.numel()))

        print('[Target Epoch %d] Global_TwoView_Confidence_Mean: %.6f Lambda: %.6f '
              'Raw_Global_Threshold: %.6f EMA_Momentum: 0.8 '
              'Global_Threshold: %.6f Threshold_View_Count: %d' %
              (i, global_mean, current_lambda, raw_global_threshold,
               thresholds[0].item(), threshold_sample_count))
        print('[Target Epoch %d] Radius_Enabled: %s' % (i, enable_radius))
        print('[Target Epoch %d] Shared_R: %.8f Radius_Ready: %s' %
              (i, reliability_bank.shared_radius.item(), reliability_bank.radius_ready.item()))

        model.train()
        source_train_iter = iter(train_loader_source)
        train_loss1 = 0.0
        train_loss2 = 0.0
        train_loss3 = 0.0
        train_proto_loss = 0.0
        train_rejected_loss = 0.0
        batch_count = 0
        pseudo_label_audit = TrainingPseudoLabelAudit()

        for original, augmented, strong, target_truth, sample_ids in train_loader_target:
            try:
                source_imgs, source_targets = next(source_train_iter)
            except StopIteration:
                source_train_iter = iter(train_loader_source)
                source_imgs, source_targets = next(source_train_iter)

            original = original.cuda(non_blocking=True)
            augmented = augmented.cuda(non_blocking=True)
            strong = strong.cuda(non_blocking=True)

            teacher.eval()
            # Teacher predicts deterministic original + weak augmentation; original raw features serve
            # kNN可靠性判断和prototype更新使用
            with torch.no_grad():
                logits1, _ = teacher(original, None, None, 'test', 'target')
                teacher_features1 = teacher_feature_hook.output.detach()
                logits2, _ = teacher(augmented, None, None, 'test', 'target')
                teacher_features2 = teacher_feature_hook.output.detach()
                pseudo_targets, confidence_idx, _ = select_dual_view_pseudo_labels(
                    logits1, logits2, thresholds
                )
                # Original-view RAW features for target-only Euclidean kNN.
                teacher_reference_features = teacher_features1

                # 传统的高置信度伪标签
                confidence_mask = confidence_idx.bool()


                agreement_mask = torch.argmax(logits1, dim=1).eq(
                    torch.argmax(logits2, dim=1)
                )
                radius_candidates = torch.zeros_like(confidence_mask)
                if enable_radius:
                    radius_candidates = (agreement_mask & ~confidence_mask
                                         & reliability_bank.radius_accepts(teacher_reference_features, pseudo_targets))
                raw_radius_candidates = radius_candidates
                if rescue_plan is not None:
                    radius_candidates = raw_radius_candidates & rescue_plan.matches(sample_ids, pseudo_targets)
                final_mask, *_ = reliability_bank.select(
                    teacher_reference_features, pseudo_targets, confidence_mask,
                    agreement_mask, sample_ids,
                    radius_candidates=radius_candidates,
                )
                # Networks.forward selects idx == 1: retain a binary mask here.
                con_idx = final_mask.float()

            # Compare true labels only after the training masks are fixed.
            batch_pseudo_targets = pseudo_targets.cpu()
            audit_masks = torch.stack(
                (agreement_mask, confidence_mask, raw_radius_candidates, final_mask)
            ).cpu().numpy()
            pseudo_label_audit.update(
                batch_pseudo_targets.numpy(), target_truth.numpy(), *audit_masks
            )

            model.train()
            # 给所有源域样本一个权重1，默认全可信
            source_con_idx = torch.ones(source_imgs.shape[0])
            # 源域图像+目标域strong augmentation
            train_imgs = torch.cat((source_imgs, strong.cpu()), dim=0).cuda(non_blocking=True)
            train_targets = torch.cat((source_targets, batch_pseudo_targets), dim=0).cuda(non_blocking=True)
            train_con_idx = torch.cat((source_con_idx, con_idx.cpu()), dim=0).cuda(non_blocking=True)

            # 清空模型参数的梯度
            optimizer.zero_grad()
            output = model(
                train_imgs, train_targets, train_con_idx, 'train', 'target',
                source_count=source_imgs.shape[0],
            )
            # 分类损失
            per_sample_loss = criterion(output[0], train_targets) * train_con_idx
            # 对真正有效的源域和目标域样本求平均分类损失
            cls_loss = per_sample_loss.sum() / train_con_idx.sum().clamp_min(1.0)
            aff_loss = output[1]
            # 分类器权重之间的正则项
            weight_loss = classifier_modulation_loss(model)
            # 把前面的源域特征切掉，只保留zt（student）
            target_student_features = student_feature_hook.output[source_imgs.shape[0]:]
            #prototype consistency原型一致性，让目标样本的 Student 特征靠近对应伪标签类别的 prototype
            proto_loss = prototype_bank.consistency_loss(
                target_student_features,
                pseudo_targets,
                con_idx,
                temperature=args.proto_temperature,
            )
            # 总损失
            loss = (
                cls_loss * args.w1
                + aff_loss * args.w2
                + weight_loss * args.w3
                + proto_loss * current_proto_weight
            )
            if args.rejected_consistency_weight > 0:
                rejected_loss = rejected_feature_consistency(
                    model.feature, augmented, teacher_reference_features, ~final_mask,
                )
                loss = loss + args.rejected_consistency_weight * rejected_loss
                train_rejected_loss += rejected_loss.detach().item()
            #反向传播
            loss.backward()
            optimizer.step()

            global_step += 1
            # 更新EMA Teacher
            update_ema_teacher(teacher, model, args.ema_decay, global_step)
            # 这是更新目标域prototype
            prototype_bank.update_target(
                teacher_reference_features, pseudo_targets, con_idx
            )

            train_loss1 += cls_loss.item()
            train_loss2 += aff_loss.item()
            train_loss3 += weight_loss.item()
            train_proto_loss += proto_loss.item()
            batch_count += 1
        if rescue_plan is not None:
            print(pseudo_label_audit.rescue_plan_markdown(i, rescue_plan))
        if args.rejected_consistency_weight > 0:
            print('[Target Epoch %d] Rejected Feature Consistency Loss: %.4f. Samples: %d' %
                  (i, train_rejected_loss / max(batch_count, 1),
                   pseudo_label_audit.counts['rejected'].sum()))
        scheduler.step()
        print('[Target Epoch %d] Classification Loss: %.3f Affinity Loss: %.3f '
              'Weight Loss: %.3f Prototype Loss: %.3f ProtoWeight: %.4f LR: %.6f' %
              (i,
               train_loss1 / max(batch_count, 1),
               train_loss2 / max(batch_count, 1),
               train_loss3 / max(batch_count, 1),
               train_proto_loss / max(batch_count, 1),
               current_proto_weight,
               optimizer.param_groups[0]['lr']))
        # 在每个epoch 后用目标域 validation set做验证
        val_acc = evaluate(
            model, val_loader_target, criterion, len(target_val), i, 'Validation'
        )
        if val_acc > best_target_val_acc:
            best_target_val_acc = val_acc
            best_pseudo_label_audit = pseudo_label_audit
            save_checkpoint(
                target_best_path, model, optimizer, scheduler, i,
                best_target_val_acc, args, teacher=teacher,
                prototype_bank=prototype_bank,
                reliability_bank=reliability_bank,
            )
            print('best target-stage validation accuracy %.4f' % best_target_val_acc)

    if args.epochs > 0:
        checkpoint = torch.load(target_best_path, map_location='cuda')
        model.load_state_dict(checkpoint['model'])
        selected_val_acc = best_target_val_acc
    else:
        checkpoint = torch.load(source_best_path, map_location='cuda')
        model.load_state_dict(checkpoint['model'])
        selected_val_acc = best_source_val_acc

    teacher_feature_hook.close()
    student_feature_hook.close()

    test_acc = evaluate(
        model, test_loader_target, criterion, len(target_test), args.epochs, 'Test'
    )
    print('best source-stage validation accuracy %.4f' % best_source_val_acc)
    if args.epochs > 0:
        print('best target-stage validation accuracy %.4f' % best_target_val_acc)
    print('selected validation accuracy %.4f' % selected_val_acc)
    print('final target test accuracy %.4f' % test_acc)
    if best_pseudo_label_audit is not None:
        print()
        print(best_pseudo_label_audit.markdown(checkpoint['epoch']))
    return test_acc


if __name__ == '__main__':
    from training_log import training_log
    with training_log():
        run_training()







