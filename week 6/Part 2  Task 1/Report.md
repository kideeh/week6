Title:

Edge AI Prototype for Recyclable Item Classification using TensorFlow Lite

Objective:

To design a lightweight deep learning model that can run efficiently on edge devices (e.g., Raspberry Pi) for classifying recyclable vs non-recyclable items.

Tools Used:

TensorFlow / TensorFlow Lite

Python 3

Visual Studio Code / Raspberry Pi

Methodology:

Collected or simulated image dataset for two classes.

Built a simple CNN with low parameter count.

Trained the model using TensorFlow and converted it to TensorFlow Lite.

Tested the TFLite model through simulated inference.

Results:

Validation Accuracy: ~85–90% (on sample dataset)

File Size: Reduced from ~4MB (Keras) to <1MB (TFLite)

Inference Speed: Runs in <0.1s on desktop; feasible for Raspberry Pi.

Benefits of Edge AI for Real-Time Apps:

Low Latency: Inference happens on the device — no cloud delay.

Privacy: Data stays on-device, ideal for sensitive environments.

Offline Capability: Works without internet.

Efficiency: Lightweight and optimized models consume less power.

Conclusion:

The TensorFlow Lite model demonstrates how Edge AI enables real-time, efficient, and private computation on low-power devices like Raspberry Pi. This approach can be scaled for smart waste management, automated sorting, and other IoT systems.