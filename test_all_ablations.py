import torch
import numpy as np
import random
import os
import gc
from sklearn.metrics import confusion_matrix
from task_sampler import TaskSampler
from wo_SSFTT_MAML_DA_RL_AdaptivePINN_hybrid import MAML_SSFTT_DA_RL_AdaptivePINN
from com_data_utils import HSI_Dataset as TargetDataset

# ========== 配置 ==========
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

NUM_TESTS = 50
N_WAY = 5
K_SHOT = 5
K_QUERY = 15
INNER_LR = 0.03
UPDATE_STEP = 20

# 四个目标域
DATASETS = {
    'pavia_centre': {'path': ('data/Pavia.mat', 'data/Pavia_gt.mat'), 'num_classes': 9},
    'botswana': {'path': ('data/Botswana.mat', 'data/Botswana_gt.mat'), 'num_classes': 14},
    'honghu': {'path': ('data/WHU_Hi_HongHu.mat', 'data/WHU_Hi_HongHu_gt.mat'), 'num_classes': 22},
    'longkou': {'path': ('data/WHU_Hi_LongKou.mat', 'data/WHU_Hi_LongKou_gt.mat'), 'num_classes': 9},
}

MODES = ['full', 'inner_only', 'outer_only', 'fixed_beta', 'ssftt_only', 'mamba_only', 'l2_smooth', 'no_salinas']
TRAIN_SEEDS = [42, 43, 44]


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(conf_mat):
    OA = np.sum(np.diag(conf_mat)) / np.sum(conf_mat)
    return OA


def evaluate_model(model_path, data_path, gt_path, num_classes):
    if not os.path.exists(model_path):
        return None

    # 完全按照你原代码：构建完整模型
    model = MAML_SSFTT_DA_RL_AdaptivePINN(
        num_classes=16, inner_lr=INNER_LR, update_step=UPDATE_STEP,
        use_agents=True, use_domain_adapter=True, use_pinn=True,
        init_pinn_weight=0.5, domain_adapter_type='binary',
        spec_dim=200, dim=128, depth=2, heads=8, mlp_dim=256, dropout=0.1
    ).to(DEVICE)

    model.load_state_dict(torch.load(model_path, map_location=DEVICE), strict=False)
    model.eval()

    # 完全按照你原代码：动态重置分类头（虽然随机，但这就是你当时的流程）
    model.set_num_classes(num_classes)

    try:
        dataset = TargetDataset(data_path, gt_path, patch_size=13, target_bands=200, use_standardize=True)
    except Exception as e:
        print(f"    [Error] Load fail: {e}")
        return None

    sampler = TaskSampler(dataset, N_WAY, K_SHOT, K_QUERY)
    all_preds, all_labels = [], []

    for i in range(NUM_TESTS):
        support_x, support_y, query_x, query_y = sampler.sample_task()
        support_x, support_y = support_x.to(DEVICE), support_y.to(DEVICE)
        query_x, query_y = query_x.to(DEVICE), query_y.to(DEVICE)

        beta = 0.0
        fast_feat_weights, fast_cls_weights = model.adapt_on_task_with_classifier(
            support_x, support_y, beta=beta, update_classifier=True, use_agent=False
        )

        orig_feat = [p.detach().clone() for p in model.feature_extractor.parameters()]
        orig_cls = [p.detach().clone() for p in model.classifier.parameters()]

        with torch.no_grad():
            for p, fw in zip(model.feature_extractor.parameters(), fast_feat_weights):
                p.data = fw
            for p, cw in zip(model.classifier.parameters(), fast_cls_weights):
                p.data = cw

            query_feats = model.feature_extractor(query_x)
            logits = model.classifier(query_feats)
            preds = logits.argmax(1).cpu().numpy()

        with torch.no_grad():
            for p, orig in zip(model.feature_extractor.parameters(), orig_feat):
                p.data = orig
            for p, orig in zip(model.classifier.parameters(), orig_cls):
                p.data = orig

        all_preds.extend(preds)
        all_labels.extend(query_y.cpu().numpy())

        del support_x, support_y, query_x, query_y, fast_feat_weights, fast_cls_weights
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    conf_mat = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))
    return compute_metrics(conf_mat)


def main():
    results = {mode: {ds: [] for ds in DATASETS} for mode in MODES}

    print(f"Using device: {DEVICE}")
    print(f"Starting testing all ablation modes: {MODES}")

    for mode in MODES:
        print(f"\n{'=' * 50}\nTesting Mode: {mode.upper()}\n{'=' * 50}")

        for train_seed in TRAIN_SEEDS:
            model_path = f"com_cls_result_{mode}_seed{train_seed}/best_model.pth"

            for ds_name, cfg in DATASETS.items():
                data_path, gt_path = cfg['path']
                if not os.path.exists(data_path):
                    print(f"  [Skipping] {ds_name} data not found: {data_path}")
                    continue

                # 这里很关键：为了保证所有消融模式的测试任务完全一致，
                # 我们把测试任务的种子固定为 42（不随模型训练种子变化）
                set_seed(42)

                oa = evaluate_model(model_path, data_path, gt_path, cfg['num_classes'])

                if oa is not None:
                    results[mode][ds_name].append(oa)
                    print(f"  Model Seed {train_seed} | {ds_name.upper()} | OA: {oa:.4f}")

    # 汇总打印
    print("\n" + "=" * 80)
    print("FINAL CROSS-DOMAIN ABLATION RESULTS (Mean OA ± Std)")
    print("=" * 80)
    print(f"{'Mode':<15} | {'PC':<15} | {'Bot':<15} | {'HH':<15} | {'LK':<15}")
    print("-" * 80)

    for mode in MODES:
        row_str = f"{mode:<15} | "
        for ds_name in DATASETS:
            if len(results[mode][ds_name]) > 0:
                m = np.mean(results[mode][ds_name]) * 100
                s = np.std(results[mode][ds_name]) * 100
                row_str += f"{m:.2f} ± {s:.2f}  | "
            else:
                row_str += f"{'N/A':<15} | "
        print(row_str)
    print("=" * 80)


if __name__ == "__main__":
    main()