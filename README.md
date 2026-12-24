# 🚀 PCMTrack

**Implementation of PCMTrack** — a trajectory-aware visual object tracking framework that integrates RGB appearance and historical motion cues through global–local prompt learning.

## 🌟 OverviewI

PCMTrack explores historical trajectories as an implicit auxiliary modality to complement visual appearance information for robust visual object tracking.

## 📢 Code Availability

⭐ If you find our work useful, please consider starring this repository!

## 🏗️ Overall Framework

PCMTrack explores historical trajectories as an implicit auxiliary modality complementary to RGB appearance. Through global–local prompt learning, PCMTrack integrates appearance-related and trajectory-derived motion cues to facilitate target representation and robust visual tracking.

![Overall Framework of PCMTrack](assets/framework.png)

## 🧩 TA-GLOCMF Module

The proposed TA-GLOCMF module integrates optimal transport and GRU-based temporal modeling to establish associations between appearance-related and motion-related representations, thereby providing complementary guidance for target localization.

![TA-GLOCMF Module](assets/Module.png)

## ⚙️ Installation, Training, and Testing

PCMTrack is built upon [OSTrack](https://github.com/botaoye/OSTrack). For environment setup, dataset preparation, and training and testing procedures, please refer to the official OSTrack repository.

🔗 **OSTrack:** https://github.com/botaoye/OSTrack

## 🙏 Acknowledgements

We sincerely thank the authors of OSTrack for their excellent work and publicly available implementation, which provides a valuable foundation for our research.

## Citation
If our work is useful for your research, please consider citing:

```Bibtex
@inproceedings{ye2022ostrack,
  title={Joint Feature Learning and Relation Modeling for Tracking: A One-Stream Framework},
  author={Ye, Botao and Chang, Hong and Ma, Bingpeng and Shan, Shiguang and Chen, Xilin},
  booktitle={ECCV},
  year={2022}
}
```
