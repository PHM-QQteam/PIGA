# 🔥 Physics-informed graph adaptation: A novel cross-domain safety monitoring method for nuclear reactor cooling systems under complex varying operating conditions

The implementation of the paper **[Physics-informed graph adaptation: A novel cross-domain safety monitoring method for nuclear reactor cooling systems under complex varying operating conditions](PAPER_LINK)**.

> After publication, `PAPER_LINK` will be replaced with the official paper/DOI link.

## Updating!

[NEWS!] The code and documentation of **PIGA** are being continuously updated.

## Brief introduction

Class-level unsupervised domain adaptation (UDA) methods provide an effective solution for safety monitoring of nuclear reactor cooling systems under complex varying operating conditions with limited labeled data. However, existing methods overlook the physical coupling among monitoring points, the dynamic evolution of pseudo-label quality, and differences in class-level distribution densities in the target domain. To this end, a novel safety monitoring framework named **physics-informed graph adaptation (PIGA)** is developed.

In PIGA, a physics-informed graph feature extractor is first constructed to capture the spatial correlations among monitoring points under varying operating conditions. Subsequently, a new dynamic high-confidence pseudo-label (DHP) selection strategy is developed to adaptively expand the confidence boundaries during training, thereby progressively introducing high-confidence target-domain samples and improving pseudo-label reliability. Besides, a novel manifold constraint distribution alignment mechanism based on the Fermat distance is designed to enforce consistency among class-level distribution densities in the target domain and achieve fine-grained cross-domain distribution alignment.

Finally, experimental results on local deformation faults in narrow rectangular reactor cooling channels demonstrate that PIGA outperforms several well-known UDA methods, achieving average classification accuracies of 95.70% and 90.05% on the varying gas-velocity and liquid-velocity transfer tasks, respectively.

## Highlights

- A **physics-informed graph feature extractor** is constructed to characterize spatial correlations among monitoring points under varying operating conditions by introducing a physically constrained weighted adjacency matrix, thereby enhancing the extraction of fault-related features.

- A **dynamic high-confidence pseudo-label (DHP) selection strategy** is proposed to construct adaptive confidence boundaries based on prior normal distribution knowledge, enabling the progressive introduction of high-confidence target-domain samples during training and improving pseudo-label reliability.

- A **manifold constraint distribution alignment mechanism** is designed to measure class-level distribution densities in the target domain using the Fermat distance and enforce their consistency, thereby suppressing inter-class confusion and enhancing the effectiveness of class-level cross-domain distribution alignment.

## Paper

**Physics-informed graph adaptation: A novel cross-domain safety monitoring method for nuclear reactor cooling systems under complex varying operating conditions**

Yangyang Wang, Yizhou Li, Quan Qian*, Bingchang Hou, Yi Qin

College of Physics and New Energy, Chongqing University of Technology, Chongqing 401135, China

School of Automation Engineering, University of Electronic Science and Technology of China, Chengdu 611731, China

State Key Laboratory of Mechanical Transmission, College of Mechanical and Vehicle Engineering, Chongqing University, Chongqing 401331, China

*Corresponding author: Quan Qian

**Paper link:** [To be updated](PAPER_LINK)

## PIGA

![image36](E:\2.Github上传\PIGA\source\image36.png)

## Citation

If you find this work useful in your research, please consider citing our paper.
