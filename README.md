# MNIST Denoising Autoencoder — Streamlit App

A Streamlit web app that loads the trained convolutional autoencoder from the supplied MNIST notebook. Users upload an image, the app converts it to 28×28 grayscale, adds Gaussian noise, and displays the model reconstruction.

## Project files

```text
mnist_denoising_streamlit/
├── app.py
├── denoising_intelligence_file.h5
├── requirements.txt
├── README.md
└── .gitignore
```

## Run locally

Use Python 3.12 for the deployment environment and, preferably, for local testing too.

```bash
python -m venv .venv
```

Activate the environment, then run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed in the terminal (usually http://localhost:8501).

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, `README.md`, and `denoising_intelligence_file.h5` to the repository root.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Select **Create app** and choose your repository and branch.
5. Set the app file path to `app.py`.
6. In **Advanced settings**, select Python 3.12.
7. Click **Deploy** and wait for the build to finish.

The model file must be committed to the repository at the same level as `app.py`. If you prefer not to store the model in GitHub and it becomes too large for your repository workflow, use Git LFS or an appropriate model-hosting location and update the loading code accordingly.

## Important model notes

- The supplied notebook trains on MNIST images shaped `(28, 28, 1)`, normalized to `[0, 1]`.
- The notebook creates Gaussian noise and clips noisy pixels to `[0, 1]`.
- The app uses the same preprocessing convention and a default noise level of `0.30`.
- Uploaded files are converted to grayscale and resized to 28×28. For best results, use a centered handwritten digit on a plain background.
- The app is for inference only; it does not retrain the model.
- The model's final layer uses ReLU. The app clips predictions to `[0, 1]` for display.

## Troubleshooting

**Model file not found:** Check that `denoising_intelligence_file.h5` is in the repository root beside `app.py`.

**Build fails while installing TensorFlow:** Check the deployment log and confirm Python 3.12 is selected. TensorFlow is a large dependency and may take several minutes to install.

**App exceeds resource limits or starts slowly:** TensorFlow uses significant memory and has a large installation footprint. Keep inference batches small (this app predicts one image at a time).

**Poor reconstruction:** The model was trained on MNIST digits, not general photographs. Use a clear, centered digit with a simple background.
