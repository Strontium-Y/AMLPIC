## Overview

Cross-domain few-shot hyperspectral image (HSI) classification remains challenging due to domain shift, neglected spectral priors, and suppressed weak boundary signals. We propose AMLPIC, a meta-learning framework with physics-inspired spectral smoothness regularization. To extract weak boundary signals, we design a task-specific dual-branch extractor, where SSFTT captures local spatial context and Mamba models long-range spectral dependencies. A physics-inspired smoothness loss, inspired by the radiative transfer equation, is embedded into MAML inner-loop updates to protect weak boundary signals. It is dynamically modulated by an adaptive weighting agent, alongside an adversarial discriminator that aligns cross-domain features. This unified mechanism preserves weak signals and ensures cross-domain stability. **On four unseen target domains under 5-way 5-shot, AMLPIC achieves state-of-the-art results on Pavia Centre (PC), Botswana (Bot), and HongHu (HH), and a competitive 89.67% on LongKou (LK). Code is available at https://github.com/Strontium-Y/AMLPIC.**

Cross-domain few-shot hyperspectral image (HSI) classification remains challenging due to domain shift, neglected spectral priors, and suppressed weak boundary signals. We propose AMLPIC, a meta-learning framework with physics-inspired spectral smoothness regularization. To extract weak boundary signals, we design a task-specific dual-branch extractor, where SSFTT captures local spatial context and Mamba models long-range spectral dependencies. A physics-inspired smoothness loss, inspired by the radiative transfer equation, is embedded into MAML inner-loop updates to protect weak boundary signals. It is dynamically modulated by an adaptive weighting agent, alongside an adversarial discriminator that aligns cross-domain features. This unified mechanism preserves weak signals and ensures cross-domain stability. **On four unseen target domains under 5-way 5-shot, AMLPIC achieves state-of-the-art results on Pavia Centre (PC), Botswana (Bot), and HongHu (HH), and a competitive 89.67% on LongKou (LK).
## Project Structure

- ├── `SSFTTnet_200_1_DA.py`
- ├── `mamba_branch.py`   
- ├── `agents.py`   
- ├──  `new_SSFTT_MAML_DA_RL_AdaptivePINN_hybrid.py` 
- 
- ├── `data_utils.py`   
- ├── `data_utils_Salinas.py`   
- ├── `com_data_utils.py`  
- ├── `task_sampler.py` 
- 
- ├── `com_train_hybrid.py`   
- ├── `com_test_adaptivePINN.py` 
- ├── `t-SNE_Botswana.py` 
- 
- ├── `run_sensitivity_T_salinas.py`  
- ├── `run_sensitivity_salinas_val2.py`   
- ├── `README.md`
