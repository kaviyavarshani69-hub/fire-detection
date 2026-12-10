# Fire Detection using a CNN

Train a CNN from scratch, evaluate it on the official DeepFire test split, and use the saved model in a local Streamlit app. The app shows an uploaded image and predicts **🔴 Fire Detected** or **🟢 No Fire Detected** with a confidence score.

**Educational prototype. Use certified fire detection systems for safety-critical monitoring.**

## 1. Check the included dataset

The [Forest Fire Dataset by alik05 on Kaggle](https://www.kaggle.com/datasets/alik05/forest-fire-dataset) is already downloaded and extracted under `dataset/Forest Fire Dataset/`.

| Partition | No fire | Fire |
| --- | ---: | ---: |
| `Training/` class folders | 760 | 760 |
| `Testing/` filenames | 190 | 190 |
| Total | 950 | 950 |

Training labels come from `nofire/` and `fire/`. Testing labels come from the `nofire_` and `fire_` filename prefixes. To restore the data later, download the archive from the linked Kaggle page and extract it into `dataset/`.

## 2. Set up Python and open JupyterLab

Choose one environment. Both use the same notebook and save the model in this project.

### Windows CPU · PowerShell

```powershell
Set-Location -LiteralPath 'D:\Projects\Fire Detection'
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

### Ubuntu WSL2 · NVIDIA GPU

Open Ubuntu with `wsl -d Ubuntu` from PowerShell, then run the commands below **inside Ubuntu**. If you have already installed `python3-venv` for the face-mask project, you can skip the first two lines. The virtual environment is specific to this project. [TensorFlow WSL2 installation guide](https://www.tensorflow.org/install/pip#windows-wsl2).

```bash
sudo apt update
sudo apt install python3-venv
python3 -m venv ~/fire-detection-venv
source ~/fire-detection-venv/bin/activate
cd '/mnt/d/Projects/Fire Detection'
python -m pip install --upgrade pip
TMPDIR=/var/tmp python -m pip install -r requirements.txt 'tensorflow[and-cuda]==2.22.0'
python -c 'import tensorflow as tf; print(tf.config.list_physical_devices("GPU"))'
python -m jupyterlab
```

The GPU check should list a GPU. If it prints `[]`, TensorFlow will train on CPU. If GPU memory runs low, restart the kernel and change `BATCH_SIZE` from `32` to `16` before rerunning the cells.

## 3. Run the notebook

Open **Fire_Detection.ipynb** in JupyterLab, select **Python 3 (ipykernel)** and run each cell with **Shift+Enter**. Save the notebook after training to retain the plots and results.

| Notebook step | What to look for |
| --- | --- |
| 1–2 | TensorFlow device, input paths, and usable image counts |
| 3 | A class-count chart and six training examples |
| 4 | Batches of 96 × 96 RGB images prepared with Pillow |
| 5–6 | A CNN built from scratch and accuracy/loss curves in `outputs/training_curves.png` |
| 7 | Test accuracy and loss, and `outputs/confusion_matrix.png` |
| 8 | `models/fire_detection_cnn.keras` and predictions on two held-out images |
| 9 | App test instructions and expected results to compare |

The notebook reserves the publisher's test split for final evaluation. Early stopping uses only the validation split. On the confusion matrix, the missed-fire count is the number of actual fire photos classified as no fire.

## 4. Launch and test the app

After you save the model, open a second terminal.

**Windows PowerShell**

```powershell
Set-Location -LiteralPath 'D:\Projects\Fire Detection'
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost
```

**Ubuntu WSL2**

```bash
source ~/fire-detection-venv/bin/activate
cd '/mnt/d/Projects/Fire Detection'
python -m streamlit run app.py --server.address localhost
```

1. Open the local address printed in the terminal.
2. Upload the two held-out test images printed by notebook step 8. Check that the preview appears and that the label and confidence agree with the notebook for each image.
3. Try one fire photo and one no-fire photo from outside the dataset. Compare the app labels against what you see in the photos and record any misses or false alarms.

A confidence percentage is the model's score for the selected label. Performance measured on DeepFire may differ from performance on indoor fires, night scenes, or other environments.

## Submission files

- `Fire_Detection.ipynb` with saved cell outputs.
- `models/fire_detection_cnn.keras` generated in notebook step 8.
- `app.py`, `fire_images.py`, and `requirements.txt`.
- `outputs/training_curves.png` and `outputs/confusion_matrix.png`.

