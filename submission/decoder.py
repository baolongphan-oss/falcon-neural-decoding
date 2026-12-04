"""Streaming TCN decoder with per-session calibration."""
from pathlib import Path
import numpy as np
import torch
from falcon_challenge.interface import BCIDecoder
from TCN.model import TCN
from TCN.data_long import SPECS

class TCNDecoder(BCIDecoder):
    def __init__(self, task_config, model_path, batch_size=1):
        super().__init__(task_config, batch_size)
        torch.set_num_threads(1)
        self.bundle = torch.load(model_path, map_location='cpu', weights_only=False)
        task = task_config.task.name
        if self.bundle['task'] != task:
            raise ValueError('Model and requested task differ')
        channels, outputs, self.history = SPECS[task]
        self.model = TCN(channels, outputs, self.bundle['hidden'], self.bundle['dropout'])
        self.model.load_state_dict(self.bundle['state_dict'])
        self.model.eval()
        self.session_models = {}
        if self.bundle.get('adaptation') == 'finetune':
            for tag, calibration in self.bundle['sessions'].items():
                model = TCN(channels, outputs, self.bundle['hidden'], self.bundle['dropout'])
                model.load_state_dict(calibration['state_dict'])
                self.session_models[tag] = model.eval()
        self.alpha = self.bundle['alpha']
        self.channels = channels
        self.tags = [None] * batch_size
        self.state = np.zeros((batch_size, channels), np.float32)
        self.windows = np.zeros((batch_size, channels, self.history), np.float32)
        self.calibrations = [None] * batch_size

    def reset(self, dataset_tags):
        if not 0 < len(dataset_tags) <= self.batch_size:
            raise ValueError('Unexpected number of session tags')
        for i, tag in enumerate(dataset_tags):

            key = self._task_config.hash_dataset(Path(tag).stem)
            if key not in self.bundle['sessions']:
                raise ValueError(f'No calibrated decoder for session {key}')
            self.tags[i] = key
            self.calibrations[i] = self.bundle['sessions'][key]
            self.state[i] = 0
            self.windows[i] = 0

    def observe(self, neural_observations):
        x = np.asarray(neural_observations, dtype=np.float32)
        n = len(x)
        self.state[:n] = self.alpha*x + (1-self.alpha)*self.state[:n]
        self.windows[:n, :, :-1] = self.windows[:n, :, 1:].copy()
        for i in range(n):
            c = self.calibrations[i]
            self.windows[i, :, -1] = (self.state[i] - c['x_mean']) / c['x_scale']

    def predict(self, neural_observations):
        self.observe(neural_observations)
        n = len(neural_observations)
        with torch.inference_mode():
            if self.session_models:
                features = np.concatenate([self.session_models[self.tags[i]].temporal(
                    torch.from_numpy(self.windows[i:i+1]))[:, :, -1].numpy() for i in range(n)])
            else:
                features = self.model.temporal(torch.from_numpy(self.windows[:n]))[:, :, -1].numpy()
        out = []
        for i in range(n):
            c = self.calibrations[i]
            out.append((features[i] @ c['weight'] + c['bias']) * self.bundle['y_scale'] + self.bundle['y_mean'])
        return np.asarray(out, dtype=np.float32)

    def on_done(self, dones):
        pass
