# Medical Image Fake Detection

Student project for Digital Image Processing (CSE 281).

## Requirements
Python 3.12, opencv-python, numpy, matplotlib

## Run the app
python main.py

## Test results
- results_50.csv: real and AI-generated images, 50 per folder.
- edit_results.csv: noise and blur edits on 20 real images of each scan type.

Both tests were run on the full dataset (500 images per folder).
The dataset folder here holds only a sample to keep the size small.
Running test_edits.py on this sample will overwrite edit_results.csv
with different results.

## Dataset
data.mendeley.com/datasets/3vjbk4rw2x/1

## Limitations
This project cannot prove that an image is real or fake.
It looks for local differences inside one image and was not designed
to detect fully AI-generated images. It is not for medical use.