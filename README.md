# Spiking neural networks for same-limb motor imagery EEG

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AlonResearch/SNN-for-MI-EEG/blob/main/MI3_SNNforMIeeg.ipynb)

This project takes LENet, a lightweight CNN for motor imagery EEG published by [Liao et al. (2025)](https://doi.org/10.1016/j.bspc.2024.107000), adapts it to a harder dataset, and converts the trained network into a spiking neural network (SNN).

The original work classifies imagined movements of different body parts. Here the classes are **rest, right elbow and right hand**. Elbow and hand belong to the same arm, so their EEG patterns are much closer to each other. The question is whether the converted SNN keeps the accuracy of the CNN while needing less energy.

## What this repository adds

This is a fork of [Liao et al.'s repository](https://github.com/XiaoJianLiao/Lightweight-and-Efficient-Spiking-Neural-Networks-for-EEG-based-Motor-Imagery-Classification). The LENet architecture and the conversion pipeline are theirs. I added:

- **Preprocessing** in MATLAB/EEGLAB for the raw recordings of the three-class dataset by [Ma et al. (2020)](https://doi.org/10.1038/s41597-020-0535-2).
- **Model changes** for the new data: 62 EEG channels instead of 22, 3 classes instead of 4, 4 s trials at 90 Hz, adjustable dropout, and a fully connected layer that sizes itself to the input.
- **Evaluation** of each CNN against its SNN, with confusion matrices and accuracy per class.
- **Energy estimate** based on the operations in each layer.
- **Activation heatmaps** to inspect what each layer responds to.
- **A CNN + LSTM notebook** as a separate, non-spiking comparison.

## How it works

1. **Preprocess.** Common average reference, 2 to 45 Hz band-pass, resampling to 90 Hz, eye artifact removal, and 4 s trials. Labels follow the event codes of the dataset: 0 = rest, 1 = hand, 2 = elbow. The saved run below used a version of the data filtered at 7 to 35 Hz.
2. **Train the CNN.** LENet applies three parallel temporal convolutions, then a spatial convolution across channels, then a feature fusion block. Two classifiers are compared: a convolutional one (CCB) and a fully connected one (FCL).
3. **Convert to an SNN.** [SpikingJelly](https://github.com/fangwei123456/spikingjelly) replaces the ReLU units with integrate-and-fire neurons and scales them by their maximum activation.
4. **Compare.** The SNN runs for 100 time steps per trial, and its summed output gives the predicted class.

## Results

Saved run in `MI3_SNNforMIeeg.ipynb`: one participant (sub-013), 961 trials, random 80/20 split, 50 epochs. The configuration table printed in the notebook still shows the sub-011 file name.

| Model | Overall accuracy | Rest | Hand | Elbow |
|:--|--:|--:|--:|--:|
| LENet CCB, CNN | 72.5% | 100% | 49.2% | 62.1% |
| LENet CCB, SNN | **73.1%** | 100% | 50.8% | 62.1% |
| LENet FCL, CNN | 66.8% | 100% | 36.1% | 56.9% |
| LENet FCL, SNN | 66.8% | 100% | 42.6% | 50.0% |

| Estimated energy per trial | CNN | SNN |
|:--|--:|--:|
| LENet CCB | 156.28 µJ | 93.15 µJ (40% lower) |

Converting to spikes did not cost accuracy in this run, and the convolutional classifier did better than the fully connected one. Rest is easy to separate. Telling elbow from hand is the hard part, and it is still an open problem here.

### Limitations

- These numbers come from one participant and one training run, so they do not show how the models generalize across people.
- Rest was recorded in separate sessions from the imagery, so part of the perfect rest accuracy may come from session differences.
- The energy figures are theoretical. They use 4.6 pJ per multiply-accumulate and 0.9 pJ per accumulate, and assume a 2% firing rate. Nothing was measured on neuromorphic hardware.
- The CNN + LSTM notebook (sub-011, 77.4% accuracy, 0.79 macro F1) picks its best epoch on the test set, so its score is optimistic and not directly comparable to the table above.

## Getting started

The full repository is about 2.7 GB because it includes EEG data. The easiest way to run it is in Colab:

1. Open the notebook with the badge above and choose a GPU runtime.
2. Download [`sub-011_eeg90hz.mat`](https://github.com/AlonResearch/SNN-for-MI-EEG/raw/main/Datasets/MI3class1Limb/derivatives/sub-011_eeg90hz.mat) (100 MB) and upload it to the Colab session.
3. In the "Loading the data" cell, set the path to `/content/sub-011_eeg90hz.mat`.
4. Run the cells in order. The architecture drawing cell is optional and needs `nnviz` and Graphviz.

The file from the saved run (sub-013, 7 to 35 Hz) is not included, so your numbers will differ from the table.

To run locally, install PyTorch and then:

```bash
pip install spikingjelly scikit-learn scipy matplotlib
```

The original scripts were written for PyTorch 1.12.1, SpikingJelly 0.0.0.0.14, scikit-learn 1.5.1 and SciPy 1.13.1.

To preprocess other participants, download the raw data from [Harvard Dataverse](https://doi.org/10.7910/DVN/RBN3XG) and use `OneSubMI3_preprocess.m`. It needs MATLAB and EEGLAB with the Neuroscan import, Biosig and AAR extensions.

## Repository layout

| Path | Contents |
|:--|:--|
| `MI3_SNNforMIeeg.ipynb` | Main notebook: training, conversion, evaluation, energy and heatmaps |
| `SNNforMIeeg.ipynb` | Earlier test of the pipeline on BCI Competition IV 2a |
| `Notebooks/MI3_LSTM_CNN.ipynb` | CNN + LSTM comparison |
| `Datasets/MI3class1Limb/` | Three-class data for sub-011 and the preprocessing code |
| `Datasets/BCICIV_2a_gdf/`, `Datasets/BCICIV_2b_gdf/` | [BCI Competition IV](https://www.bbci.de/competition/iv/) data |
| `Original ANN2SNN Scripts/` | Scripts by Liao et al., plus two evaluation scripts added here |

## Credits

If you use the architecture or the conversion method, please cite the original paper. If you use the three-class data, please cite the dataset.

- Liao et al. (2025). Constructing lightweight and efficient spiking neural networks for EEG-based motor imagery classification. *Biomedical Signal Processing and Control*, 100, 107000. https://doi.org/10.1016/j.bspc.2024.107000
- Ma et al. (2020). Multi-channel EEG recording during motor imagery of different joints from the same limb. *Scientific Data*, 7, 191. https://doi.org/10.1038/s41597-020-0535-2

Adaptation and experiments by [Arthur Alonso](https://github.com/AlonResearch).
