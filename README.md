# DeepHNMR
Deep ensembles for the prediction of H NMR parameters.
## Usage

---
### DFT predictions
Run the getDFT.py script on a folder of `.sdf` molecule files to get DFT predictions. 


### Quick Start

Run with all default settings (`DFT_test_mols`, `DFT_test_results`, `DFT_ensemble`, `8` networks, `cpu`, and `all` predictions).:

```bash
python getDFT.py
```

Run with custom paths, using `16` ensemble networks, `gpu` execution, and `mean` prediction output:

```bash
python getDFT.py \
  --inputf path/to/input_sdfs \
  --outputf path/to/output_results \
  --weights path/to/DFT_ensemble \
  --numnets 16 \
  --device gpu \
  --prediction mean
```
---
### Empirical predictions

In a similar fashion run getExp.py to get empirical predictions. Note there are 4 nets here unlike 16 for DFT.

---
### Description of folders

**DFT_test_mols**: This has the sdfs for the mols used for DFT data testing. These structures are obtained from CASCADE data. The file has shifts appended as a property, readable by rdkit, which is also from CASCADE paper data. The file has couplings provided for SOME (~1/3) molecules produced by us using PC-j as in paper.


**DFT_valid_mols**: This has the sdfs for the mols of validation set for DFT data. These structures are obtained from CASCADE data. The file has shifts appended as a property, readable by rdkit, which are also from CASCADE data. The file has couplings provided for SOME (~1/3) molecules produced by us using PC-j as in paper.

**DFT_train_mols**: This has the sdfs for the mols of DFT training set. These structures are obtained from CASCADE data. The file has shifts appended as a property, readable by rdkit, which are also from CASCADE data. The file has couplings provided for SOME (~1/3) molecules produced by us using PC-j as in paper. File is compressed (zip) just unzip to access sdfs.

**MF_test_mols**: This has the molecular force produced sdfs of the test set. These structures are also from CASCADE data. The file has shifts appended as a property, readable by rdkit, which are also from CASCADE data. The file has couplings provided for SOME (~1/3) molecules produced by us using PC-j as in paper. The shifts and couplings match the DFT_test_mols folder mols, only xyz of atoms differ


**MF_test_results, DFT_test_results, DFT_valid_results**: Results appear here you could also create your own folders, and use
the argument --outputf  <path> to specify the path to your file. The resuls include error histogram,
and an excel file with first column (mol ID obtained from sdf in the file specified by --inputf 
argument), second is the hydrogen index, third onward are individual network prediction,
last column is the ensemble/average. This is the first page of excel file, the second page is for
couplings and follows similar pattern except two atom indices.


**Exp_test_results, Exp_valid_results, Exp_test_mols, Exp_valid_mols,Exp_train_mols**: 
These are the folders for experimental data from PROSPRE paper. Inside the mols folders you will find The SDF for mols. The structure we provide is the lowest energy molecular forces conformer. You
find the headings: >  <Original Empirical Shifts (ppm)>, >  <Corrected Empirical Shifts (ppm)>, >  <DFT networks Conf Averaged Shifts (ppm)>, and >  <DFT networks Conf Averaged Couplings (Hz)>
which have shifts from original PROSPRE, and ours (if different mostly are same), and the DFT averaged results from 16 network DFT ensemble using all conformers (this was used during  empirical training), and the corresponding couplings respectively. 

**Models**: This is where  trained model weights are. 

---

## packages and versions

* `numpy` `2.3.4`
* `rdkit` `2025.9.1`
* `scikit-learn` `1.8.0`
* `scipy` `1.16.3`
* `torch` `2.6.0+cu124`
* `torchvision` `0.21.0+cu124`
* `xlsxwriter` `3.2.9`
* `openpyxl` `3.1.5`
* `matplotlib` `3.10.7`
                 

