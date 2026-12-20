# Training a Transformer from Scratch on a Microcontroller

C++ implementation of an encoder-decoder Transformer (forward pass, backpropagation,
Adam) trained entirely on a Teensy 4.1 (600 MHz Cortex-M7, 1 MiB SRAM), with
energy profiling.

- 6,736 trainable parameters, FP32, character-level (27-token vocabulary)
- Dataset: *Alice's Adventures in Wonderland* (Project Gutenberg #11)
- No external ML frameworks

## Run it

1. Install Arduino IDE + [Teensyduino](https://www.pjrc.com/teensy/td_download.html).
2. Open `TeensyTransformer.ino` (the IDE will offer to move it into a `TeensyTransformer` folder. Click OK).
3. Board: Teensy 4.1, CPU Speed: 600 MHz, USB Type: Serial.
4. Upload, open Serial Monitor at 115200, and send `t` to start training.
