"""
recurrent_networks_audio.py
Bidirectional LSTM audio classifier for ASD detection.
Fixed for TensorFlow 2.x / Python 3.10 compatibility.
"""
import numpy as np
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Activation, Dropout, Bidirectional, LSTM
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.utils import to_categorical

# ─── Hyperparameters ────────────────────────────────────────────────────────────
BATCH_SIZE = 8
NUM_EPOCHS = 10
HIDDEN_UNITS = 512


def generate_batch(x_samples, y_samples):
    """Infinite generator that yields mini-batches of (x, y)."""
    num_batches = max(1, len(x_samples) // BATCH_SIZE)
    while True:
        for batch_idx in range(num_batches):
            start = batch_idx * BATCH_SIZE
            end = min((batch_idx + 1) * BATCH_SIZE, len(x_samples))
            yield np.array(x_samples[start:end]), np.array(y_samples[start:end])


class vgg16BidirectionalLSTMAudioClassifier:
    """Bidirectional LSTM classifier for sequential audio feature vectors."""

    model_name = 'audio-bidirectional-lstm'

    def __init__(self):
        self.num_input_tokens = None   # Feature dimension per time-step
        self.nb_classes = None          # Number of output classes
        self.labels = None              # Dict: label_name -> int index
        self.labels_idx2word = None     # Dict: int index -> label_name
        self.model = None
        self.expected_frames = None     # Padded/truncated sequence length
        self.config = None

    # ── Model Architecture ────────────────────────────────────────────────────
    def create_model(self):
        model = Sequential([
            Bidirectional(
                LSTM(units=HIDDEN_UNITS, return_sequences=True),
                input_shape=(self.expected_frames, self.num_input_tokens)
            ),
            Bidirectional(LSTM(10)),
            Dense(512, activation='relu'),
            Dropout(0.5),
            Dense(self.nb_classes, activation='softmax'),
        ])
        model.compile(
            loss='categorical_crossentropy',
            optimizer='rmsprop',
            metrics=['accuracy']
        )
        return model

    # ── File Path Helpers ─────────────────────────────────────────────────────
    @staticmethod
    def get_config_file_path(model_dir_path):
        return os.path.join(model_dir_path, vgg16BidirectionalLSTMAudioClassifier.model_name + '-config.npy')

    @staticmethod
    def get_weight_file_path(model_dir_path):
        return os.path.join(model_dir_path, vgg16BidirectionalLSTMAudioClassifier.model_name + '.weights.h5')

    @staticmethod
    def get_architecture_file_path(model_dir_path):
        return os.path.join(model_dir_path, vgg16BidirectionalLSTMAudioClassifier.model_name + '-architecture.json')

    # ── Load a Saved Model ────────────────────────────────────────────────────
    def load_model(self, config_file_path, weight_file_path):
        if not os.path.exists(config_file_path):
            raise ValueError(f'Cannot locate config file: {config_file_path}')
        print(f'Loading model config from {config_file_path}')

        config = np.load(config_file_path, allow_pickle=True).item()
        self.num_input_tokens = config['num_input_tokens']
        self.nb_classes = config['nb_classes']
        self.labels = config['labels']
        self.expected_frames = config['expected_frames']
        self.labels_idx2word = {idx: word for word, idx in self.labels.items()}
        self.config = config

        self.model = self.create_model()
        if not os.path.exists(weight_file_path):
            raise ValueError(f'Cannot locate weight file: {weight_file_path}')
        print(f'Loading weights from {weight_file_path}')
        self.model.load_weights(weight_file_path)

    # ── Predict a Single Sample ───────────────────────────────────────────────
    def predict(self, x_sequence):
        """Predict class label and probabilities for a single audio feature sequence."""
        x = x_sequence
        frames = x.shape[0]
        # Pad or truncate to expected_frames
        if frames > self.expected_frames:
            x = x[:self.expected_frames, :]
        elif frames < self.expected_frames:
            temp = np.zeros((self.expected_frames, x.shape[1]))
            temp[:frames, :] = x
            x = temp

        probs = self.model.predict(np.array([x]), verbose=0)[0]
        predicted_class = np.argmax(probs)
        predicted_label = self.labels_idx2word[predicted_class]
        return predicted_label, probs

    # ── Train the Model ───────────────────────────────────────────────────────
    def fit(self, x_samples, y_samples, x_test=None, y_test=None, model_dir_path='./models/'):
        os.makedirs(model_dir_path, exist_ok=True)

        config_file_path = self.get_config_file_path(model_dir_path)
        weight_file_path = self.get_weight_file_path(model_dir_path)
        architecture_file_path = self.get_architecture_file_path(model_dir_path)

        # Determine feature dimension from first sample
        self.num_input_tokens = x_samples[0].shape[1]

        # Compute expected_frames as mean of training sequence lengths
        frames_list = [x.shape[0] for x in x_samples]
        self.expected_frames = int(np.mean(frames_list))
        print(f'Max frames: {max(frames_list)}, Expected frames (mean): {self.expected_frames}')

        # ── Pad / truncate all sequences ────────────────────────────────────
        def pad_or_truncate(samples):
            result = []
            for x in samples:
                f = x.shape[0]
                if f > self.expected_frames:
                    result.append(x[:self.expected_frames, :])
                elif f < self.expected_frames:
                    temp = np.zeros((self.expected_frames, x.shape[1]))
                    temp[:f, :] = x
                    result.append(temp)
                else:
                    result.append(x)
            return result

        x_samples = pad_or_truncate(x_samples)
        if x_test is not None:
            x_test = pad_or_truncate(x_test)

        # ── Build label index ────────────────────────────────────────────────
        self.labels = {}
        for y in y_samples:
            if y not in self.labels:
                self.labels[y] = len(self.labels)
        self.labels_idx2word = {idx: word for word, idx in self.labels.items()}
        print(f'Class labels: {self.labels}')

        self.nb_classes = len(self.labels)
        y_int = [self.labels[y] for y in y_samples]
        y_cat = to_categorical(y_int, self.nb_classes)

        if y_test is not None:
            y_test_int = [self.labels[y] for y in y_test]
            y_test_cat = to_categorical(y_test_int, self.nb_classes)
        else:
            y_test_cat = None

        # ── Save config ──────────────────────────────────────────────────────
        self.config = {
            'labels': self.labels,
            'nb_classes': self.nb_classes,
            'num_input_tokens': self.num_input_tokens,
            'expected_frames': self.expected_frames,
        }
        np.save(config_file_path, self.config)

        # ── Build and save model architecture ────────────────────────────────
        model = self.create_model()
        with open(architecture_file_path, 'w') as f:
            f.write(model.to_json())

        # ── Generators ──────────────────────────────────────────────────────
        train_gen = generate_batch(x_samples, y_cat)
        train_steps = max(1, len(x_samples) // BATCH_SIZE)

        checkpoint = ModelCheckpoint(filepath=weight_file_path, save_best_only=True, save_weights_only=True)

        if x_test is not None and y_test_cat is not None:
            test_gen = generate_batch(x_test, y_test_cat)
            test_steps = max(1, len(x_test) // BATCH_SIZE)
            history = model.fit(
                train_gen, steps_per_epoch=train_steps,
                epochs=NUM_EPOCHS, verbose=1,
                validation_data=test_gen, validation_steps=test_steps,
                callbacks=[checkpoint]
            )
        else:
            history = model.fit(
                train_gen, steps_per_epoch=train_steps,
                epochs=NUM_EPOCHS, verbose=1,
                callbacks=[checkpoint]
            )

        # Always save final weights (in case checkpoint didn't fire)
        model.save_weights(weight_file_path)
        self.model = model
        return history
