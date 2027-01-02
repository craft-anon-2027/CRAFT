# Frozen Evaluation Split Manifests

- `all2027.txt` (`n = 2,027`): Complete official ACCIDENT real surveillance benchmark.
- `iid1520.txt` (`n = 1,520`) & `iid_train507.txt` (`n = 507`): Official in-distribution (`split_in_distribution`) test and train splits.
- `ood1573.txt` (`n = 1,573`) & `ood_train454.txt` (`n = 454`): Official geo-aware (`split_geo_aware`) unseen-camera test and train splits.
- `ood_clean1304.txt` (`n = 1,304`): Strictly disjoint unseen-camera intersection `iid1520 ∩ ood1573`.
- `hwid12_split_protocol.json`: Exact deterministic class-stratified 70/30 (`seed = 0`) split specification (`1,948` train / `832` test = `2,780` valid highway clips). Run `python -B scripts/hwid.py split --out_dir configs/splits` after downloading HWID12 to materialize `hwid12_train_valid.txt` and `hwid12_test_valid.txt`.
