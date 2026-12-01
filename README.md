# 🔁 Transformers & Transfer Learning

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Hugging Face](https://img.shields.io/badge/🤗%20Transformers-FFD21E)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)

Hands-on notebooks on **pre-trained models** in NLP (BERT) and vision (ResNet50). They cover BERT's pre-training objectives, domain-adaptive pre-training followed by fine-tuning, and transfer learning for image classification.

| Notebook | Task | Key ideas | Result |
|---|---|---|---|
| [`bert_nsp_and_masked_lm.ipynb`](notebooks/bert_nsp_and_masked_lm.ipynb) | **Next-Sentence Prediction** + **Masked LM** with `bert-base-uncased` | BERT's two pre-training heads, softmax over NSP logits, top-k mask predictions | qualitative |
| [`bert_mlm_pretraining_to_imdb_classification.ipynb`](notebooks/bert_mlm_pretraining_to_imdb_classification.ipynb) | Continue **MLM pre-training** on WikiText-2, then **fine-tune** for IMDB sentiment | `DataCollatorForLanguageModeling`, `Trainer`, reusing a further-pretrained checkpoint for `BertForSequenceClassification` | demo-scale (1–2% subsets) |
| [`fill_mask_streamlit_app.ipynb`](notebooks/fill_mask_streamlit_app.ipynb) | "Fill in the blanks" assistant | 🤗 `fill-mask` pipeline packaged as a Streamlit app | app |
| [`resnet50_transfer_learning_cifar10.ipynb`](notebooks/resnet50_transfer_learning_cifar10.ipynb) | CIFAR-10 image classification | Frozen ImageNet **ResNet50** backbone + new classification head | Test accuracy **67%** (as reported in notebook) |

## Run

```bash
pip install -r requirements.txt
jupyter lab
```

The BERT notebooks were run on Google Colab (GPU) with small dataset slices to keep training fast.

## Next steps

- Unfreeze top ResNet blocks and fine-tune with a low learning rate (accuracy is currently limited by the frozen backbone and 32×32 inputs).
- Scale IMDB fine-tuning to the full dataset and report accuracy/F1.

## Author

**Ahmed Ashraf AbdelTawab**, AI Engineer · [LinkedIn](https://www.linkedin.com/in/ahmed-ashraf-aa00b5304) · [Kaggle](https://www.kaggle.com/ahmedashraf299)
