# Myoelectric gesture recognition for a new wearer (real data)

Prosthetic and wearable controllers must work for a person the model has never seen. This project
measures that gap on real forearm surface EMG and tests what closes it.

Data: [UNNLobachevsky/EMG_data_for_gestures](https://github.com/UNNLobachevsky/EMG_data_for_gestures):
raw 8-channel Myo armband recordings of 36 people, two recording series each. This project uses the six
gestures every subject performed (rest, fist, wrist flexion, wrist extension, radial deviation, ulnar deviation).
Reference: Lobov et al., Sensors 2018, 18(4):1122.

    git clone --depth 1 https://github.com/UNNLobachevsky/EMG_data_for_gestures data/emg
    pip install -r requirements.txt
    python evaluate.py data/emg        # prints results, writes figures to ../../assets and results.json
    python -m pytest                   # set EMG_DATA=data/emg to include the dataset test

## Method
200 ms windows with 50% overlap, kept inside a single gesture (first 250 ms after onset and last 100 ms
before release removed). Five time-domain features per channel: log mean absolute value, log RMS, log
waveform length, zero-crossing rate, slope-sign-change rate (40 features). Shrinkage linear discriminant
analysis (LDA) unless stated. All test data is each person's second series.

## Results (accuracy, mean over 36 subjects; chance 16.7%)
| Setting | Mean | Worst subject |
|---|---|---|
| A. Train on the same person's series 1 | 95.0% | 82.1% |
| B. New wearer, trained on the other 35 people | 79.6% | 27.9% |
| B2. Same, with label-free per-subject standardization | 86.3% | 38.8% |
| B2 with logistic regression / random forest | 86.3% / 86.9% | 43.1% / 29.9% |
| C. B2 plus 10 labelled windows per gesture from the wearer | 88.8% | 45.8% |
| C. Wearer's own 10 windows per gesture only | 93.9% | 81.4% |
| C. Wearer's own 3 windows per gesture only | 90.0% | 72.8% |

Window length (B2): 81.2% at 50 ms, 84.6% at 100 ms, 86.3% at 200 ms, 87.5% at 400 ms. Longer windows add control delay.

Takeaways: a model trained on other people loses about 15 points on a new wearer and fails badly for a few
individuals; unlabeled per-person standardization recovers about 7 points; a short labelled calibration from
the wearer beats pooling other people's data, and rescues the worst cases. Model choice mattered far less than calibration.

## Limits
- Offline classification of static gestures, not closed-loop prosthesis control.
- The two series per person appear to be recorded about a minute apart (file names), so within-person
  results exclude day-to-day electrode shift and overstate real-world accuracy.
- The dataset description does not say whether subjects have limb loss; results may not transfer to prosthesis users.
- The calibration weighting (x10) was fixed, not tuned. Windows overlap, so 10 windows is roughly one second of
  recording per gesture. Calibration windows are random draws (3 per subject); standard deviations are across subjects.
