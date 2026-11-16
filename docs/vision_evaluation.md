# Vision module

The manuscript reports a hand/object detector F1 score of 0.98. The authors confirmed a 1,000-image dataset, an 80:20 random image split and an IoU matching threshold of 0.5. These conditions are author-confirmed; this release does not independently recalculate the F1 score.

The inspected runtime script references a YOLOv7 checkpoint and uses image size 640, confidence threshold 0.35 and non-maximum-suppression IoU threshold 0.45. These runtime settings are different from the evaluation matching threshold and the confidence operating point used to report F1.

The inspected archives did not contain the referenced checkpoint, full detector source tree, labelled dataset/split manifest or evaluation output. The available camera/inference source is preserved in the authors' private archive. It is not presented as a complete detector training or F1-reproduction pipeline.
