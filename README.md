# Plant Leaf Disease Detection with a Deep CNN

Undergraduate project (BE, Information Science and Engineering), Dayananda Sagar College of Engineering, Bangalore.
Anirudh Bharadwaj Ramesh · [LinkedIn](https://www.linkedin.com/in/anirudh-bharadwaj-ramesh/)

A convolutional neural network that identifies **38 classes of healthy and diseased crop leaves** from a single photo,
with a Streamlit web app where you upload a leaf image and get a diagnosis in seconds.

![Sample leaves from 8 of the 38 classes](home_page.jpeg)

## Results

| Metric | Score |
|---|---|
| Validation accuracy | **94.6%** (17,572 images) |
| Training accuracy | 97.8% (70,295 images) |
| Macro F1 (validation) | 0.95 across 38 classes |

![Training and validation accuracy over 10 epochs](images/accuracy_curve.png)

The full 38 × 38 confusion matrix is in [`images/confusion_matrix.png`](images/confusion_matrix.png).

## Dataset

[New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) (Kaggle), an augmented version of PlantVillage:
about 87,000 RGB leaf images across 14 crops (apple, corn, grape, potato, tomato and others) and 38 healthy or disease classes,
split 80/20 into training and validation, plus 33 test images. Only the 33 test images are included here (in `test/test/`);
download the full dataset from Kaggle and place the `train` and `valid` folders next to the notebooks to retrain.

## Model

A deep CNN built from scratch in TensorFlow/Keras (7.8M parameters):

- Input: 128 × 128 RGB images
- 5 convolutional blocks (32, 64, 128, 256, 512 filters), each with two 3 × 3 convolutions and 2 × 2 max pooling
- Dropout 0.25, then a 1,500-unit dense layer with dropout 0.4
- Softmax output over 38 classes
- Adam optimiser with a low learning rate (0.0001) to keep training stable, categorical cross-entropy, 10 epochs

The project presentation also discusses AlexNet and ResNet as the wider design approach; the code in this repo implements and
evaluates the custom CNN above.

## Repository layout

| File | What it is |
|---|---|
| `train_plant_disease_model.ipynb` | Data loading, model building, training, evaluation (classification report, confusion matrix) |
| `test_plant_disease_model.ipynb` | Loads the trained model and predicts the disease for a single test image |
| `src/plant_disease/` | The notebook pipeline as a Python package: `train.py`, `evaluate.py` and `predict.py` command-line scripts sharing one model definition |
| `tests/` | Pytest checks for the class list, top-k ranking, bundled images, model shape, `predict.py` and `train.py` input, the dataset helpers and settings, the evaluation and training helpers, and the output of the three command-line scripts |
| `app.py` | Streamlit web app: Home, About and Disease Recognition (upload an image, get a prediction) |
| `docs/project_presentation.pdf` | Project presentation: problem, objectives, architecture, diagrams and results |
| `images/` | Accuracy curve and confusion matrix from the training notebook |
| `test/test/` | The dataset's 33 test images, so the test notebook and the app work out of the box |
| `home_page.jpeg` | Banner shown on the app's Home page (sample leaves from the dataset) |

## Running it

```bash
pip install -r requirements.txt
jupyter notebook train_plant_disease_model.ipynb   # trains and saves trained_plant_disease_model.keras
streamlit run app.py                               # web app (needs the saved model)
```

The trained model file (`trained_plant_disease_model.keras`) is not committed; running the training notebook creates it.

### As Python scripts

The same pipeline runs without Jupyter, from the project root:

```bash
export PYTHONPATH=src
python -m plant_disease.train --epochs 10 --plot-out accuracy_curve.png   # train and save the model
python -m plant_disease.evaluate --cm-out confusion_matrix.png            # accuracy, per class report, confusion matrix
python -m plant_disease.predict test/test --top 3                         # diagnose every test image
python -m pytest tests                                                    # quick checks, no dataset needed
```

## Tech stack

Python · TensorFlow · Keras · NumPy · Pandas · Matplotlib · Seaborn · scikit-learn · OpenCV · Streamlit · Jupyter Notebook

## Licence

[MIT](LICENSE)
