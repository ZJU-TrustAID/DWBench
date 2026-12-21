import torch
import numpy as np
import random
from torchvision import transforms
from .Watermark import Watermark
import cv2
from skimage.metrics import peak_signal_noise_ratio as psnr
import pywt
from scipy.fftpack import dct, idct
from tabulate import tabulate

class DWT_DCT_Watermark(Watermark):
    def __init__(self,
                 watermark_rate: float,
                 random_seed: int = 42,
                 alpha: float = 5.0,
                 bit_length: int = 1024,
                 bit_seq_path: str = None):
        super().__init__()
        self.watermark_rate = watermark_rate
        self.random_seed = random_seed
        self.alpha = alpha
        self.bit_length = bit_length
        self.transform = transforms.ToPILImage()
        if bit_seq_path:
            bit_seq_tensor = torch.load(bit_seq_path, map_location='cpu')
            if isinstance(bit_seq_tensor, dict):
                bit_seq_tensor = bit_seq_tensor.get('bit_seq', bit_seq_tensor[list(bit_seq_tensor.keys())[0]])

            if isinstance(bit_seq_tensor, torch.Tensor):
                bit_seq_array = bit_seq_tensor.cpu().numpy()
            else:
                bit_seq_array = bit_seq_tensor

            self.bit_seq = bit_seq_array.astype(np.uint8).flatten()[:bit_length]

        else:
            self.bit_seq = np.random.RandomState(random_seed).randint(0, 2, bit_length)


    def _to_cv2_image(self, tensor):
        image = tensor.mul(255).round().clamp(0, 255).byte().cpu().numpy().transpose(1, 2, 0)
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    def _to_tensor_image(self, array):
        image = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        return tensor

    def get_watermarked_train_set(self, train_set):
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)
        total_len = len(train_set)
        indices = list(range(total_len))
        random.shuffle(indices)
        num_watermarked = int(total_len * self.watermark_rate)
        wm_indices = set(indices[:num_watermarked])

        watermarked_set = []
        audit_set = []

        for i in range(total_len):
            item = train_set[i]
            image_tensor = item["image"]
            prompt = item["prompt"]
            image_cv = self._to_cv2_image(image_tensor)

            if i in wm_indices:
                watermarked_cv = self._embed_bits_color(image_cv, self.bit_seq, self.alpha)
                image_tensor = self._to_tensor_image(watermarked_cv)
                audit_set.append({"image": image_tensor, "prompt": prompt})
            watermarked_set.append({"image": image_tensor, "prompt": prompt})

        self.audit_set = audit_set
        return watermarked_set

    def get_watermarked_sample(self, img: torch.Tensor) -> torch.Tensor:
        img_cv = self._to_cv2_image(img)
        watermarked_cv = self._embed_bits_color(img_cv, self.bit_seq, self.alpha)
        return self._to_tensor_image(watermarked_cv)


    def audit_model(self) -> dict:
        if self.audit_set is None:
            raise ValueError("Error")

        correct_bits = 0
        total_bits = 0

        per_image_bit_acc = []
        total_num = 0

        bit_accuracy_ranges = {
            "0.0-0.2": 0,
            "0.2-0.3": 0,
            "0.3-0.4": 0,
            "0.4-0.5": 0,
            "0.5-0.6": 0,
            "0.6-0.7": 0,
            "0.7-0.8": 0,
            "0.8-1.0": 0
        }


        for item in self.audit_set:
            image_tensor = item['image']
            image_cv = self._to_cv2_image(image_tensor)

            extracted_bits = self._extract_bits_color(image_cv, len(self.bit_seq), self.alpha)
            expected_bits = self._tiled_bits(len(extracted_bits))
            bit_acc = np.sum(extracted_bits == expected_bits) / len(expected_bits)
            per_image_bit_acc.append(bit_acc)

            correct_bits += np.sum(extracted_bits == expected_bits)
            total_bits += len(expected_bits)

        accuracy = correct_bits / total_bits
        count_above_055 =0
        for acc in per_image_bit_acc:
            total_num += 1
            if 0.0 <= acc < 0.2:
                bit_accuracy_ranges["0.0-0.2"] += 1
            elif 0.2 <= acc < 0.3:
                bit_accuracy_ranges["0.2-0.3"] += 1
            elif 0.3 <= acc < 0.4:
                bit_accuracy_ranges["0.3-0.4"] += 1
            elif 0.4 <= acc < 0.5:
                bit_accuracy_ranges["0.4-0.5"] += 1
            elif 0.5 <= acc < 0.6:
                bit_accuracy_ranges["0.5-0.6"] += 1
            elif 0.6 <= acc < 0.7:
                bit_accuracy_ranges["0.6-0.7"] += 1
            elif 0.7 <= acc < 0.8:
                bit_accuracy_ranges["0.7-0.8"] += 1
            elif 0.8 <= acc <= 1.0:
                bit_accuracy_ranges["0.8-1.0"] += 1

            if acc>0.55:
                count_above_055 += 1


        headers = ["Metric"] + list(bit_accuracy_ranges.keys())
        row_counts = ["Image Count"] + [str(v) for v in bit_accuracy_ranges.values()]
        table = tabulate([row_counts], headers=headers, tablefmt="grid")


        vsr = 0
        if float(count_above_055/total_num) > 0.75:
            vsr = 1

        return {
            "Bit Accuracy": round(accuracy, 4),
            "num_images": len(self.audit_set),
            "bit_accuracy_ranges": bit_accuracy_ranges,
            "count > 0.55":count_above_055,
            "TPR": float(count_above_055/total_num),
            "VSR": vsr
        }


    # Combined DWT-DCT watermarking of Al-Haj (2007), as cited for DWT-DCT by Luo et al. (2023):
    # 2-level DWT -> HL2 sub-band -> 4x4 blocks -> DCT -> two key-generated PN sequences added with
    # gain alpha to the mid-band coefficients; extraction compares the correlation with each PN sequence.
    # The color image is handled on its luminance (Y) channel. The message is repeated cyclically so that
    # every block carries one bit, and bit accuracy is measured on the raw per-block decisions.
    MID_BAND = np.array([[0, 0, 1, 1],
                         [0, 1, 1, 0],
                         [1, 1, 0, 0],
                         [1, 0, 0, 0]], dtype=bool)

    def _pn_sequences(self):
        rng = np.random.RandomState(self.random_seed)
        n = int(self.MID_BAND.sum())
        return rng.standard_normal(n), rng.standard_normal(n)

    def _tiled_bits(self, n):
        return np.resize(np.asarray(self.bit_seq, dtype=np.uint8), n)

    def _hl2(self, Y):
        LL1, (LH1, HL1, HH1) = pywt.dwt2(Y, 'haar')
        LL2, (LH2, HL2, HH2) = pywt.dwt2(HL1, 'haar')
        return (LL1, LH1, HH1), (LL2, LH2, HH2), HL2

    def _blocks(self, HL2):
        rows, cols = HL2.shape
        return [(i, j) for i in range(0, rows - rows % 4, 4) for j in range(0, cols - cols % 4, 4)]

    def _embed_bits_color(self, img, bit_seq, alpha):
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        Y, Cr, Cb = cv2.split(ycrcb)
        Y = Y.astype(np.float64)

        level1, level2, HL2 = self._hl2(Y)
        pn_0, pn_1 = self._pn_sequences()
        positions = self._blocks(HL2)
        bits = self._tiled_bits(len(positions))
        new_HL2 = HL2.copy()

        for (i, j), bit in zip(positions, bits):
            block_dct = dct(dct(HL2[i:i+4, j:j+4].T, norm='ortho').T, norm='ortho')
            block_dct[self.MID_BAND] += alpha * (pn_1 if bit == 1 else pn_0)
            new_HL2[i:i+4, j:j+4] = idct(idct(block_dct.T, norm='ortho').T, norm='ortho')

        LL1, LH1, HH1 = level1
        LL2, LH2, HH2 = level2
        new_HL1 = pywt.idwt2((LL2, (LH2, new_HL2, HH2)), 'haar')[:LH1.shape[0], :LH1.shape[1]]
        new_Y = pywt.idwt2((LL1, (LH1, new_HL1, HH1)), 'haar')[:Y.shape[0], :Y.shape[1]]
        new_Y = np.clip(np.round(new_Y), 0, 255).astype(np.uint8)
        merged = cv2.merge([new_Y, Cr, Cb])
        return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

    def _extract_bits_color(self, img, bit_length, alpha):
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        Y, _, _ = cv2.split(ycrcb)
        Y = Y.astype(np.float64)

        _, _, HL2 = self._hl2(Y)
        pn_0, pn_1 = self._pn_sequences()
        extracted_bits = []

        for i, j in self._blocks(HL2):
            block_dct = dct(dct(HL2[i:i+4, j:j+4].T, norm='ortho').T, norm='ortho')
            mid = block_dct[self.MID_BAND]
            corr_0 = np.corrcoef(mid, pn_0)[0, 1]
            corr_1 = np.corrcoef(mid, pn_1)[0, 1]
            extracted_bits.append(1 if corr_1 > corr_0 else 0)

        return np.array(extracted_bits, dtype=np.uint8)
    def get_watermarked_test_set(self, test_set):
        pass
