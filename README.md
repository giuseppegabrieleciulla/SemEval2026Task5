# SemEval 2026 Task 5 - Plausibility Detection

## 1. Introduction & Objective

This repository contains our technical implementation for **SemEval 2026 Task 5: Plausibility Detection**. The objective is to develop a model capable of predicting the plausibility of short stories on a continuous scale (1-5), running effectively on high-end consumer hardware while maintaining competitive performance.

**Key challenges addressed:**

- Memory limitations of consumer GPUs
- The subjective nature of "plausibility" (annotator disagreement)
- The specific "Accuracy within Standard Deviation" evaluation metric
- Multi-task learning across different story types

## 2. Repository Structure

```
SemEval2026Task5/
├── Train.ipynb                     # Main training notebook with complete pipeline
├── finalDataset/                   # Dataset preparation and augmentation
│   ├── train.json                  # Base training data
│   ├── dev.json                    # Development/validation data
│   ├── test.json                   # Test data
│   ├── train_grouped.json          # Semantically grouped training data
│   ├── train_hold_out.json         # Hold-out training split
│   ├── validation_hold_out.json    # Hold-out validation split
│   ├── fold_*.json                 # K-fold cross-validation splits (5 folds)
│   ├── *_BT.json                   # Back-translated augmented data
│   ├── *_RRL.json                  # Round-Robin augmented data
│   ├── pretrain*.json              # Pretraining datasets
│   ├── pretrain_maker.py           # Script to generate pretraining data
│   ├── back_translation.py         # Back translation augmentation
│   ├── train_fold_maker.py         # K-fold split generation
│   └── train_split_hold_out.py     # Hold-out split generation
└── predictions_ensamble/           # Ensemble prediction utilities
    └── ensamble_maker.py           # Ensemble model predictions
```

## 3. Data Preparation and Augmentation

### 3.1 Semantic Group Split

A critical preprocessing step is the **semantic group split** for train-validation division. Unlike random splitting, we group examples by their `(precontext, sentence, homonym)` signature to ensure that all variations of a single story context are assigned entirely to either the training or validation set. This prevents data leakage and ensures validation metrics accurately reflect true generalization performance.

### 3.2 Data Augmentation Strategies

To enhance model robustness and generalization, we implemented multiple data augmentation techniques:

#### Back Translation (BT)
- **Files**: `*_BT.json`, `back_translation.py`
- **Purpose**: Generate paraphrased versions of stories while preserving semantic meaning
- **Implementation**: Translate text to an intermediate language and back to English

#### Round-Robin Learning (RRL)
- **Files**: `*_RRL.json`, `train_RRL_maker.py`
- **Purpose**: Create diverse training examples through systematic rotation

#### K-Fold Cross-Validation
- **Files**: `fold_1.json` through `fold_5.json`, `train_fold_maker.py`
- **Purpose**: Enable robust model evaluation across 5 different train-validation splits
- **Usage**: Set `config['database_fold']` to 1-5 for specific fold, or -1 for full training data

#### Pretraining Strategy
- **Files**: `pretrain*.json`, `pretrain_maker.py`
- **Purpose**: Domain adaptation through distant supervision
- **Variants**:
  - `pretrain.json`: Base pretraining data
  - `pretrain_distant.json`: Extended distant supervision
  - `pretrain_distant_009.json`: Filtered distant supervision (threshold 0.09)
  - `*_hold_out.json`: Pretraining hold-out splits

## 4. Model Architecture

### 4.1 Base Model Selection

We selected **`microsoft/deberta-v3-large`** (approximately 435M parameters) as our backbone.

- **Rationale**: DeBERTa-v3 utilizes a disentangled attention mechanism and Replaced Token Detection (RTD) pre-training objective, demonstrating superior performance on NLU tasks
- **LoRA Integration**: Optional LoRA (Low-Rank Adaptation) support for parameter-efficient fine-tuning
- **Memory Optimization**: Gradient checkpointing enabled to allow full fine-tuning on consumer GPUs

### 4.2 Input Representation

The model processes inputs in a sequence-pair format:

```
[CLS] <Meaning + Example> <Story> [SEP] <Ending> [SEP]
```

Where:
- **Meaning + Example**: `{homonym}: {judged_meaning}. Example: {example_sentence}`
- **Story**: `Story: {precontext} {sentence}`
- **Ending**: The story ending to evaluate for plausibility

**Key design decisions:**
- **Max Sequence Length**: 512 tokens (configurable)
- **Truncation Strategy**: `only_first` - preserves critical ending information
- **Custom Tokens**: Optional support for special delimiter tokens (currently disabled)

### 4.3 Pooling Strategies

Multiple pooling strategies are implemented and selectable via configuration:

- **CLSPooling**: Use `[CLS]` token representation (**RECOMMENDED**)
- **MeanPooling**: Average all token representations
- **MaskedMeanPooling**: Average specific masked regions
- **MaskedMaxPooling**: Max pooling over masked regions
- **WeightedLayerPooling**: Weighted combination of multiple layers
- **LSTMPooling**: LSTM over layer representations
- **GRUPooling**: Bidirectional GRU over layer representations

> [!IMPORTANT]
> **Experimental Finding**: Despite theoretical advantages, standard **CLSPooling** consistently outperformed all alternatives (MeanPooling, WeightedLayerPooling, LSTMPooling, GRUPooling). This suggests the pretrained `[CLS]` token already encapsulates sufficient sentence-level semantics for this task.

### 4.4 Regression Head

The model uses a configurable regression head with:
- Dropout regularization (configurable)
- Layer-wise learning rate decay
- Optional layer reinitialization
- Bounded output activation (sigmoid → [1, 5] scaling)

## 5. Training Strategy & Loss Engineering

### 5.1 Composite Loss Function

We implemented a multi-component loss function to handle the task's unique challenges:

#### Negative Log-Likelihood Loss (NLL)
- **Weight**: `w_nll_loss`
- **Purpose**: Core regression objective with uncertainty weighting
- **Implementation**: BCE-based bounded regression with per-sample uncertainty scaling

#### Spearman Correlation Loss
- **Weight**: `w_spearman_loss`
- **Purpose**: Encourage correct ranking of plausibility scores
- **Implementation**: Differentiable approximation using temperature-controlled sigmoid

#### Accuracy-Aware Loss (Optional)
- **Weight**: `w_acc_loss`
- **Purpose**: Directly optimize for the competition metric
- **Implementation**: Soft approximation of step function for "within standard deviation" criterion

#### Standard Deviation Loss (Optional)
- **Weight**: `w_stdev_loss`
- **Purpose**: Additional uncertainty-aware regularization

### 5.2 Custom Batch Sampler

We implemented a **SmartUniqueGroupBatchSampler** that groups all examples sharing the same `(story, homonym)` tuple into a single batch, sorted by sequence length. This design:

- Prevents semantic variations of the same story from appearing in the same batch
- Reduces gradient noise by ensuring each batch contains diverse semantic contexts
- Optimizes GPU memory usage through length-based sorting

> [!TIP]
> **Performance Impact**: This custom sampler improved evaluation metrics by approximately **6%** by stabilizing gradient updates for related semantic variations.

### 5.3 Optimization Strategy

#### Optimizer: AdamW with Parameter Groups
- **Learning Rates**:
  - `lr_head`: Learning rate for regression head
  - `lr_body`: Learning rate for transformer body
  - `layer_decay`: Exponential decay for lower layers (recommended: ~0.56)
  - `layers_to_optimize`: Number of top layers to fine-tune (1-24)

#### Layer-wise Learning Rate Decay (LLRD)

LLRD applies exponentially decaying learning rates to deeper layers:

```python
for i, layer in enumerate(reversed(transformer_layers)):
    lr_layer = lr_body * (layer_decay ** i)
```

> [!IMPORTANT]
> **Experimental Finding**: Optuna selected an aggressive decay rate of **0.56** paired with learning rate **4×10⁻⁴**, yielding a **5% improvement**. This suggests:
> - Lower layers (syntax/grammar) require preservation
> - Upper layers need substantial task-specific adaptation
  
#### Scheduler Options
- Warmup phase with linear schedule
- Cosine annealing with warm restarts
- ReduceLROnPlateau for adaptive learning rate

#### LoRA Configuration (Optional)
```python
{
    'use_lora': True,
    'lora_r': 8,              # Rank of decomposition
    'lora_alpha': 8,          # Scaling factor
    'lora_dropout': 0.1,      # Dropout for LoRA layers
}
```

### 5.4 Advanced Training Features

- **Gradient Accumulation**: Effective larger batch sizes on limited memory
- **Mixed Precision Training**: FP16 for memory efficiency
- **Frozen Epochs**: Initial epochs with frozen backbone
- **Pretraining Phase**: Optional domain adaptation stage
- **Restart Epochs**: Periodic scheduler restarts
- **5-Fold Cross-Validation**: Reduces prediction variance (see Section 8.4)

## 6. Hyperparameter Optimization (Optuna)

The training pipeline includes integrated Optuna support for automated hyperparameter tuning:

```python
config = {
    'use_optuna': False,
    'n_trials': 200,
    'target_param': 'accuracy_wsd',  # or 'spearman'
    'enable_prune': False,
    'optuna_optimization_params': {
        'lr_body': {'min': 1e-6, 'max': 5e-4, 'log': True},
        'layer_decay': {'min': 0.10, 'max': 1.0, 'log': False},
        'layers_to_optimize': {'min': 1, 'max': 24},
        'lr_head': {'min': 5e-6, 'max': 1e-3, 'log': True},
        'weight_decay': {'min': 0.01, 'max': 0.3},
        'dropout': {'min': 0.01, 'max': 0.3},
        'w_nll_loss': {'min': 0.0, 'max': 1.0},
        'w_spearman_loss': {'min': 0.0, 'max': 1.0},
    }
}
```

## 7. Loss Function Design

### 7.1 Hybrid Loss Function

We adopted a weighted sum of **MSE** (Mean Squared Error) and **Soft Rank Spearman Loss**:

```python
Loss_total = w_nll * Loss_MSE + w_spearman * Loss_SpearmanRank
```

**Rationale**:
- **MSE Component**: Direct regression objective for accurate plausibility prediction
- **Spearman Component**: Encourages correct relative ranking of plausibility scores, ensuring the model learns ordinality

The differentiable Spearman approximation uses temperature-controlled sigmoid to create a smooth ranking loss that guides gradient descent toward better correlation with human judgments.

## 8. Evaluation Metrics

The model is evaluated on multiple metrics:

- **Accuracy within Standard Deviation (Accuracy WSD)**: Primary competition metric
  - Prediction is correct if `|pred - true| < max(stdev, 1.0)`
- **Spearman Correlation**: Measures ranking quality
- **Mean Absolute Error (MAE)**: Regression accuracy
- **Root Mean Squared Error (RMSE)**: Penalizes large errors

## 9. Experimental Results & Ablation Studies

### 9.1 Successful Optimizations

| Strategy | Impact | Finding |
|----------|--------|----------|
| **Custom Batch Sampler** | +6% | Grouping semantic variants stabilized gradients |
| **Layer-wise LR Decay** | +5% | Aggressive decay (0.56) with lr=4e-4 optimal |
| **CLSPooling** | Baseline | Outperformed all alternative pooling strategies |
| **Hybrid Loss (MSE + Spearman)** | Core | Direct regression + ranking optimization |
| **5-Fold Cross-Validation** | Stability | Reduced variance, no significant metric boost |

### 9.2 Negative Results

Several enhancement strategies proved **detrimental** or **ineffective**:

> [!CAUTION]
> **Backtranslation Augmentation**
> - **Result**: Increased noise and caused overfitting
> - **Reason**: Synthetic paraphrases introduced semantic drift that confused plausibility judgments
> - **Recommendation**: Avoid using `use_back_translation_data: True`

> [!CAUTION]
> **Alternative Model Checkpoints**
> - **Tested**: NLI-fine-tuned models (e.g., `DeBERTa-v3-large-mnli-fever-anli`)
> - **Result**: No benefits over base `microsoft/deberta-v3-large`
> - **Reason**: NLI pretraining did not transfer well to plausibility regression

> [!CAUTION]
> **Intermediate Pretraining on Synthetic Datasets**
> - **Result**: No measurable improvement
> - **Reason**: Distant supervision data quality insufficient for meaningful adaptation

### 9.3 Cross-Validation Insights

While **5-Fold Cross-Validation** did not significantly boost primary metrics due to limited dataset size (~2000 training examples), it provided:
- **Reduced prediction variance** compared to single-split training
- **Better uncertainty estimates** for model performance
- **Robustness validation** across different data distributions

## 10. Key Features

✅ **Flexible Data Augmentation**: Multiple augmentation strategies (BT, RRL, K-fold)  
✅ **Memory Efficient**: LoRA, gradient checkpointing, mixed precision  
✅ **Advanced Loss Engineering**: Multi-component loss with uncertainty weighting  
✅ **Semantic Grouping**: Prevents data leakage in validation  
✅ **Hyperparameter Optimization**: Integrated Optuna support  
✅ **Multiple Pooling Strategies**: Configurable pooling mechanisms  
✅ **Layer-wise Fine-tuning**: Selective layer optimization with decay  
✅ **Ensemble Support**: Utilities for combining multiple model predictions  

## 11. References

1. He, P., Gao, J., & Chen, W. (2021). **DeBERTa: Decoding-enhanced BERT with Disentangled Attention**. _arXiv preprint arXiv:2006.03654_.
2. Hu, E. J., et al. (2021). **LoRA: Low-Rank Adaptation of Large Language Models**. _arXiv preprint arXiv:2106.09685_.
3. Akiba, T., et al. (2019). **Optuna: A Next-generation Hyperparameter Optimization Framework**. _KDD 2019_.
4. Edunov, S., et al. (2018). **Understanding Back-Translation at Scale**. _EMNLP 2018_.

## 12. Citation

If you use this code for your research, please cite:

```bibtex
@misc{semeval2026task5,
  title={SemEval 2026 Task 5: Plausibility Detection - Technical Implementation},
  author={Your Name},
  year={2026},
  howpublished={\url{https://github.com/giuseppegabrieleciulla/SemEval2026Task5}}
}
```

## 13. License

This project is created for SemEval 2026 Task 5. Please refer to the task organizers for data licensing information.

## 14. Contact

For questions or issues, please open an issue in the repository or contact the maintainers.