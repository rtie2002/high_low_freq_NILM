# Stage 1 temporal pooling architecture and validation result

## Purpose

Stage 1 converts one isolated appliance event into a 128-dimensional reference
vector. The future reference-conditioned NILM model will receive this vector
with an aggregate-power waveform to request the target appliance.

The Stage 1 classifier is used only during training and validation. It checks
whether the reference vector contains enough information to identify the
appliance type. The five fixed training classes are kettle, fridge, dishwasher,
washing machine and microwave.

The important Stage 1 output for the future system is the 128-dimensional
reference vector, not the five class scores.

## Event selection and house split

The source files contain prepared, quality-checked isolated appliance events.
Each event includes OFF context before and after the appliance ON period. Stage
1 reads the waveform in watts and its appliance label from the prepared
reference-event CSV files. It does not read aggregate power during this stage.

The split is by whole house, not by random events. Every event from one house
belongs to exactly one split. This avoids a model seeing the same household in
both training and validation or test.

| Split | Houses | Events | Use |
|---|---|---:|---|
| Training | REFIT H1, H8, H12, H17, H18, H19, H21 and UK-DALE H3 | 65,184 | Fit Z-score, update model weights and create the later reference bank |
| Validation | REFIT H6, H7 and H10 | 29,103 | Select the training epoch and tune settings |
| Test | REFIT H4, H13 and H16 | 34,361 | Final frozen-model evaluation only |
| Excluded from Stage 1 | REFIT H2, H20 and UK-DALE H2, H5 | — | Kept for the existing MART protocol |

| Appliance | Training events | Validation events | Test events |
|---|---:|---:|---:|
| Kettle | 5,668 | 5,612 | 2,826 |
| Fridge | 53,011 | 17,487 | 27,889 |
| Dishwasher | 527 | 939 | 408 |
| Washing machine | 1,323 | 1,206 | 706 |
| Microwave | 4,655 | 3,859 | 2,532 |

The large fridge count must not dominate learning. Training therefore retains
all events in the pool but samples by appliance and house with balanced weights.
In expectation, each of the five appliances has the same 20% probability of
being selected for a training presentation. Within an appliance, each training
house has the same total probability. Events within that house are then equally
likely.

## One training batch

The configured batch size is 20. A batch is created by randomly drawing 20
training events from the balanced weighted pool. It usually contains about four
events from each appliance, although an individual batch can differ because the
draw is random.

The five event lengths can differ:

```text
batch of 20 events
  kettle event            [25 time points]
  fridge event            [48 time points]
  dishwasher event        [310 time points]
  washing-machine event   [382 time points]
  microwave event         [12 time points]
  ... 15 other events
```

The data loader does not pad these waveforms to one large rectangle. It keeps a
list of 20 one-dimensional tensors. The encoder applies its shared convolution
layers to one event at a time, then stacks the resulting fixed-length vectors.

```text
20 variable-length waveforms
        ↓ shared encoder
20 reference vectors, each with 128 values
        ↓ shared classifier
20 rows of five appliance scores
```

## Normalization

The training events calculate one Z-score mean and standard deviation. The
calculation uses balanced event weights, so 53,011 fridge events do not control
the scale. The same saved training mean and standard deviation normalize
training, validation and test waveforms.

```text
training events only → mean and standard deviation
all splits            → (power - training mean) / training standard deviation
```

Validation and test events never contribute to the normalization values.

## Input and batch handling

Each prepared reference event is one appliance-power waveform sampled every
eight seconds. Events have different lengths. For example, a kettle event can
be short, while a dishwasher event can contain a long programme.

The data loader first applies one Z-score calculated from training houses only:

```text
normalized power = (power in watts - training mean) / training standard deviation
```

One batch contains 20 events. It is a Python list instead of one rectangular
tensor because every event can have a different number of time points.

```text
batch = [event 1 with L1 points, event 2 with L2 points, ..., event 20 with L20 points]
```

The shared encoder processes every event with the same convolution weights.
After pooling, every event becomes a fixed 128-dimensional vector, regardless
of its original length.

## Previous architecture

The previous encoder had three one-dimensional convolution layers followed by
one global pooling operation over the full event.

```mermaid
flowchart LR
    A[Normalized appliance power<br/>1 × L] --> B[Conv1d<br/>1 → 32, kernel 5]
    B --> C[ReLU]
    C --> D[Conv1d<br/>32 → 64, kernel 3]
    D --> E[ReLU]
    E --> F[Conv1d<br/>64 → 64, kernel 3]
    F --> G[ReLU<br/>64 × L]
    G --> H[Whole-event mean<br/>64 values]
    G --> I[Whole-event maximum<br/>64 values]
    H --> J[Concatenate<br/>128 values]
    I --> J
    J --> K[Linear layer<br/>128 → 128]
    K --> L[Reference vector<br/>128 values]
    L --> M[Linear classifier<br/>128 → 5]
    M --> N[Five class scores]
```

The convolution layers preserve the event length. The receptive field at the
last convolution is nine time points, or 72 seconds at the eight-second
sampling interval.

The old global pooling creates two summaries.

| Summary | Shape | Information retained |
|---|---:|---|
| Mean pooling | 64 values | Typical feature strength over the full event |
| Maximum pooling | 64 values | Strongest occurrence of each feature |

This representation can recognise that a waveform contains a heating period,
low-power period or high-power peak. It loses most information about where
these stages occur in the cycle. A long dishwasher and a long washing-machine
cycle can therefore produce similar whole-event summaries.

## Current temporal-pooling architecture

The convolution layers are unchanged. The only model change is the pooling
stage. The current model keeps both the old whole-event summary and separate
summaries for the early, middle and late thirds of the waveform.

```mermaid
flowchart LR
    A[Normalized appliance power<br/>1 × L] --> B[Three shared Conv1d + ReLU layers<br/>64 × L]

    B --> C[Whole event<br/>mean 64 + maximum 64]
    B --> D[Early region<br/>mean 64 + maximum 64]
    B --> E[Middle region<br/>mean 64 + maximum 64]
    B --> F[Late region<br/>mean 64 + maximum 64]

    C --> G[Concatenate<br/>512 values]
    D --> G
    E --> G
    F --> G

    G --> H[Linear embedding layer<br/>512 → 128]
    H --> I[Reference vector<br/>128 values]
    I --> J[Linear classifier<br/>128 → 5]
    J --> K[Five class scores]
```

The implementation uses adaptive average pooling and adaptive maximum pooling
with three output regions. It divides every variable-length feature sequence
into early, middle and late relative positions. A long event has three broad
sections. A very short kettle or microwave event can have overlapping adaptive
regions, so no padding or fabricated time point is required.

| Pooling source | Number of values |
|---|---:|
| Whole event mean and maximum | 128 |
| Early-region mean and maximum | 128 |
| Middle-region mean and maximum | 128 |
| Late-region mean and maximum | 128 |
| Concatenated pooling vector | 512 |
| Final reference vector | 128 |

## Why temporal pooling helps

The two long-cycle appliances can include similar local signatures, including
high-power heating, a low-power pause and several transitions. The order and
relative location of these signatures carry useful information.

For example, two events may have the same overall mean power and similar peak
power. The old encoder can make them similar because it only asks whether a
feature occurred somewhere. The temporal encoder can distinguish these cases:

```text
Event A: strong heating early  → lower power later
Event B: lower power early     → strong heating later
```

The new representation therefore has a coarse view of the cycle structure
without forcing all events to one fixed length. It adds no recurrent layers,
does not resample the input waveform, and does not remove short-event detail.

## Controlled validation comparison

Both experiments used the same five-class task, same training and validation
houses, same 2,151 saved validation events, same five-reference training-house
bank and the same centroid cosine-matching rule. The comparison isolates the
effect of temporal pooling within the encoder.

| Metric | Whole-event pooling | Temporal pooling | Change |
|---|---:|---:|---:|
| Classifier overall accuracy | 92.42% | 98.09% | +5.67 percentage points |
| Classifier macro-averaged F1 score (macro-F1) | 0.929 | 0.982 | +0.053 |
| Embedding cosine-match accuracy | 84.98% | 94.51% | +9.53 percentage points |
| Embedding cosine-match macro-F1 | 0.852 | 0.948 | +0.096 |
| Dishwasher classifier recall | 76.96% | 97.61% | +20.65 percentage points |
| Dishwasher embedding recall | 47.17% | 85.43% | +38.26 percentage points |
| Dishwasher → washing-machine embedding errors | 239 | 63 | −176 events |

The latest temporal-pooling checkpoint was selected at epoch 16. Its validation
report is in `results/stage1/reference_encoder_8_3_3_temporal_pooling/`.

### Dishwasher and washing-machine confusion

The critical improvement is in reference-vector matching because Stage 2 will
use the reference vector rather than the Stage 1 classifier.

| True appliance | Prediction | Whole-event pooling | Temporal pooling |
|---|---|---:|---:|
| Dishwasher | Dishwasher | 217 / 460 | 393 / 460 |
| Dishwasher | Washing machine | 239 / 460 | 63 / 460 |
| Washing machine | Dishwasher | 7 / 491 | 7 / 491 |
| Washing machine | Washing machine | 443 / 491 | 447 / 491 |

Temporal pooling reduces the major dishwasher-to-washing-machine error while
leaving the reverse error essentially unchanged. This supports the conclusion
that the original whole-event pooling removed useful appliance-cycle position
information.

## Training objective

For each event in a batch, the classifier produces five raw class scores. The
cross-entropy loss increases when the score for the true appliance is low and
decreases when it is high. AdamW updates the shared convolution, embedding and
classifier weights from the loss gradient.

```text
event waveform → 128-dimensional vector → five class scores → cross-entropy loss
```

During inference for Stage 1.5 and Stage 2, the classifier is not needed. The
encoder turns selected training-house reference events into vectors. Vectors of
the same target appliance form a reference bank.

## Training, validation and testing sequence

One training step is one complete learning update.

```text
1. Draw 20 balanced training events.
2. Normalize each waveform with the training Z-score.
3. Encode each waveform into a 128-dimensional vector.
4. Produce five class scores per vector.
5. Calculate Cross-Entropy against the known appliance labels.
6. Backpropagation calculates the gradient for every trainable weight.
7. AdamW applies one weight update.
```

The current configuration has 100 training steps per epoch:

```text
100 steps × 20 events = 2,000 training-event presentations per epoch
```

An event can appear more than once because the sampler draws with replacement.
This happens often for dishwasher and washing-machine events because their
training pools are smaller. It happens much less often for fridge events.

After the 100 updates, validation starts. The model switches to evaluation mode
and no gradients or weight updates are made. Current code scores all 29,103
events from the three validation houses. It calculates each appliance's mean
Cross-Entropy, then averages the five appliance means. This macro validation
loss prevents the 17,487 fridge events from deciding the best epoch by
themselves. The code also records overall accuracy, per-appliance F1 and
macro-F1.

```text
training epoch → all validation events → macro validation loss
       ↑                                          ↓
       └──── AdamW continues only when training ──┘
```

The checkpoint with the lowest macro validation loss becomes `best.pt`. If the
macro validation loss does not improve for 12 epochs, early stopping ends the
run.

Testing begins only after the architecture and checkpoint are frozen. The test
script loads `best.pt`, uses references selected only from training houses, and
scores all 34,361 test events. Test results must never be used to choose a
model, a learning rate or a stopping epoch.

## Remaining limits

This result is validation performance, not final test performance. The final
test must use only REFIT H4, H13 and H16 after choosing the architecture and
all settings. The current comparison also uses an earlier saved validation
subset of 2,151 events. Future experiments configured to score all 29,103
validation events must be compared only with other runs that use that same
full-validation protocol.

The temporal-pooling model has a larger embedding projection layer, 512 to 128
instead of 128 to 128. Its improvement therefore reflects both richer temporal
position information and a larger projection layer. A later controlled ablation
can separate these two effects if needed.
