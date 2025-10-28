# Instructions

Download dataset from [https://data.mendeley.com/datasets/v8xyr7tnbx/2](https://data.mendeley.com/datasets/v8xyr7tnbx/2) and place into data

```
unrar x BarnVN-50.rar
mv BarkVN-50_mendeley/ original

python scripts/resize_dataset.py

python train_resnet.py
python train_efficientnet.py
python train_vit.py
python train_vlm_classifier.py

# For the next three commands select model from inside file

python eval.py # manually store output to latency_results.csv if you want charts

python onnx_latency.py

python torchscript_latency.py

```