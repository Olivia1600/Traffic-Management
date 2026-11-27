# Local traffic model weights

These weights are pinned copies for local prototyping. Their SHA-256 values are
checked in here so the source and exact files can be reviewed.

| File | Purpose and classes | Source revision | SHA-256 | Model-card license |
|---|---|---|---|---|
| `helmet.pt` | Helmet / without-helmet detection (`With Helmet`, `Without Helmet`) | [iam-tsr/yolov8n-helmet-detection](https://huggingface.co/iam-tsr/yolov8n-helmet-detection/tree/59b68b03b60314badb0c19ebcc3b95baa8241cf8) | `c8eb324e365cf4faeab491d9cc301535ec745171b55e8b1acadea62be5101a9d` | MIT |
| `license_plate.pt` | Generic license-plate region detection | [Koushim/yolov8-license-plate-detection](https://huggingface.co/Koushim/yolov8-license-plate-detection/tree/9aaa5cd490abe0c165882ba87f4f62658ab54d01) | `2d95861825bb4184404344c9cf809f40fd31dba785fe54e8ba5b9a3583789822` | MIT |

The helmet model's reported metrics (precision 0.855, recall 0.808, mAP@0.5
0.881) are from its model card, not from this project or Indian traffic footage.
The plate model has no published validation metrics or evidence that it is
optimized for Indian plates. EasyOCR is run only on detected plate crops, and
recognized text is retained only when it matches a supported Indian format.

Rider count is estimated with the `person` class from the configured vehicle
detector (`yolov8n.pt` by default); the helmet model itself does not identify
people. Counting people in a motorcycle crop can still be wrong when riders
overlap or nearby people enter the crop.

These models are an experimental starting point, not a validated enforcement
system. Validate and, if necessary, fine-tune them on representative footage
with lawful, documented data rights before operational use. Require human review
of each potential violation, protect plate/evidence data, set a retention policy,
and do not connect signal recommendations directly to physical lights.

The model-card licenses do not establish the license of the underlying training
datasets or grant rights to any captured traffic footage. Review all model,
dataset, and Ultralytics distribution terms for the intended deployment.
