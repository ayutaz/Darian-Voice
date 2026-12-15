# Model training

The aligner calculates the duration of each phoneme.
The reader predicts timing, pitch, energy and the spectrum in 80 frequency bands.
The vocoder converts these predictions to speech at 24 kHz.
Each frame represents 256 samples.

| Model | Reader | Channels | Vocoder | Final checkpoint |
| --- | --- | ---: | --- | --- |
| Clear | `plain` | 96 | `base` | Reader mix and vocoder step 3600 |
| Nano | `fold` | 48 | `micro` | Step 25000 |
| Pico | `fold` | 32 | `nano` | Step 35000 |

The `fold` reader shares projection weights between layers.
The pronunciation model has 32 channels and five layers.
It uses the checkpoint at step 36000.
Both pronunciation files include this model.

## Prepare a new run

Use the [installation procedure](README.md#make-a-speech-file) first.
Run the commands in sequence from the repository directory.
Use the same shell for all steps.

1. Install the training software.

   ```sh
   python -m pip install ".[train]"
   ```

2. Make a file named `work/manifest.jsonl`.

   Put one JSON object on each line.
   Use a different identifier for each file.
   Keep each sentence in only one group.

   | Field | Value |
   | --- | --- |
   | `i` | File identifier without the extension |
   | `text` | Text of the sentence |
   | `split` | `train` for training or `dev` for validation |

3. Put each mono file in `work/audio/<i>.flac`.
   Replace `<i>` with the file identifier.
   Include files for both groups.

4. Calculate the acoustic features.

   ```sh
   python -m darian.prepare work darian/weights/english.lex
   ```

5. Train the aligner.

   ```sh
   python -m darian.train_aligner work run/align --steps 14000
   ```

6. Calculate the phoneme boundaries.

   ```sh
   python -m darian.align work run/align/ema-14000.pt --sharpen
   ```

## Train Clear

The trainer uses AdamW.
It increases the learning rate at the start of each stage.
It then decreases the rate along a cosine curve.
The trainer calculates an exponential moving average of the weights for each checkpoint.

The `--steps` option sets the length of the schedule.
The `--until` option stops the run at the specified step.
To continue after an interruption, repeat the same command with `--resume`.

1. Train the reader in three stages.

   ```sh
   python -m darian.train_reader work run/r1 --edges --steps 66000 --until 12000 \
     --crop 152 --drop 0.085 --seed 93271 --every 3000
   python -m darian.train_reader work run/r2 --start run/r1/ema-12000.pt --edges \
     --steps 50000 --until 20000 --lr 0.00102 --warm 250 --drop 0.095 \
     --crop 152 --dev 48 --seed 827443 --every 2500
   python -m darian.train_reader work run/r3 --start run/r2/ema-20000.pt --edges \
     --steps 6220 --until 1000 --lr 0.00044 --warm 165 --drop 0.108 \
     --crop 151 --dynamics 0.37 --seed 952781 --every 900
   ```

2. Combine the last two checkpoints.

   The fractions below give the contribution of stage 2 to each layer.
   Stage 3 supplies the remainder.

   ```sh
   python - <<'PY'
   import torch

   previous = torch.load("run/r2/ema-20000.pt", weights_only=True)
   final = torch.load("run/r3/ema-1000.pt", weights_only=True)
   shares = {"duration": 0.65, "prosody": 0.55, "before": 0.19, "pcond": 0.15}
   for name, weight in final.items():
       share = shares.get(name.split(".")[0], 0.05)
       weight.lerp_(previous[name], share)
   with open("run/r3/reader.pt", "xb") as file:
       torch.save(final, file)
   PY
   ```

3. Train the vocoder.

   Stage 2 adds a waveform discriminator.
   Stage 3 uses a discriminator that checks the phase of the signal.

   ```sh
   python -m darian.train_vocoder work run/v1 --model base --steps 34000 \
     --aug 0.93 --seed 728665 --every 2000
   python -m darian.train_vocoder work run/v2 --model base --start run/v1/ema-34000.pt \
     --steps 21600 --until 3600 --lr 0.00062 --warm 280 --frames 42 --aug 0.68 \
     --critic 0.32 --stream --dev 14 --seed 153445 --every 1800
   python -m darian.train_vocoder work run/v3 --model base --start run/v2/ema-3600.pt \
     --steps 13800 --until 3600 --lr 0.00052 --warm 210 --frames 45 --aug 0.54 \
     --critic 0.54 --phase --stream --dev 16 --seed 392468 --every 1200
   ```

## Train Nano and Pico

The Clear reader and vocoder supply the reference predictions.
Their weights stay fixed.
The trainer changes timing, pitch and energy during each run.
It compares the duration, pauses, spectrum and filter response of each model with the reference predictions.

1. Train the initial reader and vocoder for Nano.

   ```sh
   python -m darian.train_reader work run/nr --method fold --c 48 --edges --stream \
     --steps 65250 --until 3750 --lr 0.0021 --warm 380 --drop 0.054 --crop 145 \
     --dynamics 0.15 --articulation 0.23 --seed 221304 --every 3750
   python -m darian.train_vocoder work run/nv1 --model micro --stream --steps 30200 \
     --until 12000 --lr 0.00187 --warm 270 --frames 40 --aug 0.72 --seed 918235 --every 3000
   python -m darian.train_vocoder work run/nv2 --model micro --start run/nv1/ema-12000.pt \
     --steps 39750 --until 1000 --lr 0.00102 --warm 290 --frames 44 --aug 0.7 \
     --critic 0.34 --phase --stream --dev 3 --seed 442819 --every 2500
   ```

2. Train both parts of Nano together.

   ```sh
   python -m darian.train_echo work run/nano --reader run/r3/reader.pt --wave run/v3/ema-3600.pt \
     --start run/nr/ema-3750.pt --decoder run/nv2/ema-1000.pt --model micro --c 48 \
     --steps 62250 --until 25000 --lr 0.00148 --warm 288 --crop 132 --drop 0.039 --seed 581928
   ```

3. Train both parts of Pico from initial random weights.

   ```sh
   python -m darian.train_echo work run/pico --reader run/r3/reader.pt --wave run/v3/ema-3600.pt \
     --model nano --c 32 --steps 83500 --until 35000 --lr 0.00224 --warm 480 \
     --crop 124 --drop 0.021 --seed 955170 --every 5000
   ```

## Export the weights

The encoder puts 64 matrix weights in each block.
Each weight uses five bits.
Each block has one 16-bit scale.
The encoder stores other tensors in 16-bit floating point format.

1. Calculate the optional weights for speech variation and breath sounds.

   The first command needs two or more clips of similar length and style.
   The second command needs seven or more unvoiced pauses.
   If a command cannot find sufficient clips or pauses, omit that command and its option from `extras`.

   ```sh
   python -m darian.takes work run/takes.pt
   python -m darian.breath work run/breath.pt
   extras="--takes run/takes.pt --breath run/breath.pt"
   ```

2. Export Nano with the correction for quantization errors.

   ```sh
   python -m darian.pack run/nano/ema-25000.pt run/nano/audio-25000.pt run/nano.bin \
     --bits 5 --calibrate work $extras
   ```

3. Make temporary files for Clear and Pico.

   ```sh
   python -m darian.pack run/r3/reader.pt run/v3/ema-3600.pt run/clear-temp.bin --bits 5 $extras
   python -m darian.pack run/pico/ema-35000.pt run/pico/audio-35000.pt run/pico-temp.bin \
     --bits 5 --calibrate work $extras
   ```

4. Adjust the last reader layer for Clear and Pico.

   The adjustment corrects the mean and covariance of the spectrum.

   ```sh
   python -m darian.balance run/clear-temp.bin work run/r3/reader.pt run/r3/final.pt
   python -m darian.balance run/pico-temp.bin work run/pico/ema-35000.pt run/pico/final.pt
   ```

5. Export Clear and Pico.

   ```sh
   python -m darian.pack run/r3/final.pt run/v3/ema-3600.pt run/clear.bin --bits 5 $extras
   python -m darian.pack run/pico/final.pt run/pico/audio-35000.pt run/pico.bin --bits 5 $extras
   ```

6. Check each voice with the same sentence.

   ```sh
   python -m darian run/clear.bin darian/weights/english.lex "The light is on." clear.wav
   python -m darian run/nano.bin darian/weights/english.lex "The light is on." nano.wav
   python -m darian run/pico.bin darian/weights/compact.lex "The light is on." pico.wav
   ```

   Listen for missing words, incorrect stress and sudden changes in volume.
