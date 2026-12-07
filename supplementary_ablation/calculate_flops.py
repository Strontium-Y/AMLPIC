import torch
from wo_SSFTT_MAML_DA_RL_AdaptivePINN_hybrid import MAML_SSFTT_DA_RL_AdaptivePINN

# 初始化完整模型
model = MAML_SSFTT_DA_RL_AdaptivePINN(num_classes=16)

# 统计推理参数量
inference_params = 0
breakdown = {}

for name, param in model.named_parameters():
    # 排除仅用于训练时的 RL Agent 容器
    if "agent_container" in name:
        continue
    
    # 统计各个模块的参数量
    if "feature_extractor" in name:
        module = "Feature Extractor (SSFTT+Mamba)"
    elif "classifier" in name:
        module = "Classifier"
    elif "domain_classifier" in name:
        module = "Domain Classifier"
    elif "pinn" in name:
        module = "PINN"
    elif "weight_agent" in name:
        module = "AWA (Weight Agent)"
    else:
        module = "Other"

    if module not in breakdown:
        breakdown[module] = 0
    breakdown[module] += param.numel()
    inference_params += param.numel()

print("="*50)
print("Inference Parameter Breakdown:")
print("-" * 50)
for mod, count in breakdown.items():
    print(f"{mod:<30}: {count / 1e6:.4f} M")
print("-" * 50)
print(f"{'TOTAL INFERENCE PARAMS':<30}: {inference_params / 1e6:.4f} M")
print("="*50)