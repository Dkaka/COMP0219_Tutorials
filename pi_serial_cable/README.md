# Connect your Raspberry Pi 5 or CM5 to the Wind Tunnel Logger

In Part 1 your NUCLEO board sent its wind speed to the Wind Tunnel Logger through its USB cable. In Part 2 your
wind speed comes from a Raspberry Pi 5 or a Compute Module 5 (CM5) development kit. This tutorial shows how to connect the Pi to the
laptop with the Adafruit USB to TTL serial cable, how to set up the software, and what your program must send for
the demonstration.

You need about 20 minutes. You connect the cable and switch on the serial port only once.

**Contents**

1. [The Adafruit cable and how it works](#1-the-adafruit-cable-and-how-it-works)
2. [Cable connection](#2-cable-connection)
3. [Software set-up](#3-software-set-up)
4. [Data format for the demonstration](#4-data-format-for-the-demonstration)
5. [Example programs](#5-example-programs)
6. [Checklist for the demonstration](#6-checklist-for-the-demonstration)
7. [Troubleshooting](#7-troubleshooting)

---

## 1. The Adafruit cable and how it works

A NUCLEO board has a USB serial port built in, so the laptop sees it as soon as you plug in its USB cable. The
Raspberry Pi has no built-in USB serial port: its USB-C socket is used for power, not for a serial connection to
your laptop. Instead, the Pi has a serial port, called a *UART*, on two pins of its 40-pin *GPIO header* (the two rows
of metal pins along one edge of the board):

- **pin 8 (GPIO14, TXD)**, where the Pi sends data, and
- **pin 10 (GPIO15, RXD)**, where the Pi receives data.

The **Adafruit USB to TTL serial cable** (Adafruit product 954) connects these pins to the laptop. A small chip in its
USB plug (a Silicon Labs CP2102) turns the pins' signals into a USB serial port on the laptop. So the laptop sees a
serial port, as it did with the NUCLEO, and the Wind Tunnel Logger reads it in the same way.

The cable has a USB plug at one end and four separate wires at the other end:

| Wire | Connect it to | Why |
| --- | --- | --- |
| Black | Pin 6 (GND) | Ground. The Pi and the cable need the same 0 V reference. |
| White | Pin 8 (GPIO14, TXD) | The white wire *receives* into the USB plug, so it goes to the pin where the Pi *sends*. |
| Green | Pin 10 (GPIO15, RXD) | The green wire *sends* from the USB plug, so it goes to the pin where the Pi *receives*. The logger does not need it, but connect it anyway, so that its loose end cannot touch another pin. |
| Red | **Nothing** | It carries 5 V from the laptop's USB port. |

> [!CAUTION]
> **Never connect the red wire to any pin.** It carries 5 V from the laptop's USB port. On a 5 V pin it would join
> the laptop's 5 V to the Pi's own 5 V supply, which can damage the laptop's USB port or the Pi. On any other pin,
> 5 V can destroy the Pi's 3.3 V electronics. Before you start, put a piece of tape over its metal end so that it
> cannot touch anything.

The signals on the white and green wires are 3.3 V, the same as the Pi's GPIO pins, so you can connect them directly.

The Pi keeps its own power supply on its USB-C socket. The laptop does not power the Pi, so your camera program can
use the full power of the Pi.

### What you need

- The Adafruit USB to TTL serial cable.
- Your Raspberry Pi 5 or CM5 development kit, with its own power supply.
- A laptop with the Wind Tunnel Logger installed: **version 1.1.0 or newer** for the demonstration (version 1.0.1
  from Part 1 is enough only for the connection test in section 3.4). See the
  [Wind Tunnel Logger instructions](https://github.com/Dkaka/COMP0219_Tutorials#readme).

## 2. Cable connection

Before you connect or move any wire, shut down the Pi (`sudo shutdown now`), wait about 10 seconds until it has
finished shutting down, and unplug its power supply. Keep the cable's USB plug out of the laptop until the wires are
connected.

### Where the cable goes

These two pictures show the whole set-up from above. The black, white and green wires go onto the 40-pin header of
the Pi. The USB plug goes into the laptop. The red wire stays free, with tape over its end. The Pi gets its power from
its own power supply, not from the laptop.

![Raspberry Pi 5: where the cable goes](images/pi5_cable_overview.png)

![CM5 development kit: where the cable goes](images/cm5io_cable_overview.png)

### Find pin 1, then pins 6, 8 and 10

The pins of the 40-pin header are numbered in pairs. Pin 1 and pin 2 are at one end of the header: pin 1 on one row
and pin 2 on the other row. All odd-numbered pins (1, 3, 5, ...) are on the same row as pin 1. All even-numbered pins
(2, 4, 6, ...) are on the other row. Pins 6, 8 and 10 are the 3rd, 4th and 5th pins of the even row, counted from the
pin 1 end.

**Raspberry Pi 5.** The top of the board usually has no mark on pin 1, so find it by its position. The header runs
along one long edge of the board. Pin 1 is at the end of the header that is farthest from the USB and Ethernet ports,
on the inner row (the row away from the edge of the board). The even row, with pins 6, 8 and 10, runs along the edge
of the board.

![Raspberry Pi 5: pin 1 and the pins for the cable](images/pi5_cable_pins.png)

The same picture turned by 180 degrees (USB ports on the left) is
[images/pi5_cable_pins_rot180.png](images/pi5_cable_pins_rot180.png).

**CM5 development kit.** The header is on the CM5 IO board, inside the metal case. It is labelled **J8** and
**Raspberry Pi HAT** on the board. Open the case as in section C of the
[CM5 guide](../tutorials/week06_pi_setup/CM5_Dev_Kit_Guide.md) (four screws on the sides). Pin 1 is at the end of the header
that is nearer to the short edge of the board, on the row next to the round coin battery (labelled BT1 in the
picture). Lead the three wires out of the
case through a gap or a slot, or leave the top of the case off while you work.

![CM5 IO board: pin 1 and the pins for the cable](images/cm5io_cable_pins.png)

The same picture turned by 180 degrees is
[images/cm5io_cable_pins_rot180.png](images/cm5io_cable_pins_rot180.png).

### Connect and check

1. Make sure that the Pi's power supply is unplugged and that the cable's USB plug is not in the laptop. Put a piece
   of tape over the metal end of the red wire.
2. Push the black wire onto pin 6, the white wire onto pin 8 and the green wire onto pin 10.
3. Check all three wires once more against the picture, and check that the red wire touches nothing.
4. Plug the Pi's power supply back in.

## 3. Software set-up

### 3.1 On the Pi: switch on the serial port (once)

On a new Raspberry Pi OS system the serial port on pins 8 and 10 is switched off. Open a terminal on the Pi and type
these two commands. The first command adds the line `dtparam=uart0=on` to the end of the file
`/boot/firmware/config.txt`. The second command restarts the Pi.

```bash
echo "dtparam=uart0=on" | sudo tee -a /boot/firmware/config.txt
sudo reboot
```

After the restart, open a terminal again and check that the port exists:

```bash
ls -l /dev/ttyAMA0
```

If this prints a line that ends in `/dev/ttyAMA0`, the port is ready. Your programs use the name `/dev/ttyAMA0` for
the serial port on pins 8 and 10.

Do not use the *Serial Port* option of `raspi-config`, and do not add `enable_uart=1` to `config.txt`. Those settings
are for the Linux console (the text login screen). They can send the console's messages to pins 8 and 10, where they
would mix with your wind speeds.

### 3.2 On the Pi: Python and pyserial

Your program writes to the serial port with the Python package *pyserial* (`import serial`). pyserial comes with
Raspberry Pi OS, and the `comp0219` environment from Week 6 can use it, because that environment was made with
`--system-site-packages`. You do not need to install anything. Run your programs with the `comp0219` environment
activated, as in the other Part 2 tutorials:

```bash
source ~/comp0219/bin/activate
```

### 3.3 On the laptop: the Wind Tunnel Logger and the cable's port

**For the demonstration, you need Wind Tunnel Logger version 1.1.0 or newer.** Your program sends a wind speed and
its uncertainty on each line (section 4), and version 1.0.1 cannot read the uncertainty. Version 1.1.0 shows your
uncertainty under your reading (for example `± 0.084 m/s`), draws it as a band around your line in the plot, and
saves it in the last column of the saved CSV files.

For the connection test in section 3.4, version 1.0.1 is still enough, because that test sends only a wind speed.
Both versions read the cable's port like any other serial port. In a test with this cable, the logger received the
whole demonstration test protocol at 200 lines per second without losing a line.

Plug the cable's USB plug into the laptop. In the Wind Tunnel Logger, the cable's port appears in the *Your board*
list, with *CP2102* or *CP210x* in its name. If you want to check which port your laptop gave the cable:

- **Windows:** open Device Manager and look under *Ports (COM & LPT)* for a port with a name such as
  *Silicon Labs CP210x USB to UART Bridge (COM5)*. Note the COM number. If no new port appears, wait a minute
  while Windows installs the driver, then look again.
- **macOS:** the port is called `/dev/cu.usbserial-0001`, or a similar name that starts with `/dev/cu.usbserial`.
- **Linux:** the port is usually `/dev/ttyUSB0`, or `/dev/ttyUSB1` if another USB serial device is plugged in.

Older cables of the same product have a Prolific PL2303 chip instead. Their port has *PL2303* or *Prolific* in its
name, and they work in the same way.

### 3.4 Check the connection with a test signal

Before you send your own measurement, check the cable, the wiring and the software with a test signal. Save this
program on the Pi as `send_test.py`. It opens `/dev/ttyAMA0` at 115200 *baud*, which is the speed of the serial link
in bits per second. It sends a wind speed that goes slowly up and down between 4 and 6 m/s, 200 lines per second, for
60 seconds. It sends only a speed, without an uncertainty, so it works with every version of the logger, including
1.0.1.

```python
#!/usr/bin/env python3
"""Send a test wind speed (4 to 6 m/s, one cycle every 10 s) over the GPIO serial port, 200 lines per second."""
import math
import time

import serial

SECONDS = 60
RATE = 200                                       # lines per second

port = serial.Serial("/dev/ttyAMA0", 115200)     # the serial port on pins 8 and 10
start = time.monotonic()
for n in range(SECONDS * RATE):
    speed = 5 + math.sin(2 * math.pi * (n / RATE) / 10)
    port.write(f"{speed:.3f}\n".encode())        # one wind speed in m/s, then a new line
    time.sleep(max(0.0, start + (n + 1) / RATE - time.monotonic()))
print(f"Done: sent {SECONDS * RATE} lines.")
```

Then:

1. Start the Wind Tunnel Logger on the laptop. Set *Ground truth* to **Simulated (bench test)**. Choose the cable's
   port under *Your board* and press **Connect**.
2. On the Pi, with the `comp0219` environment activated (section 3.2), run `python3 send_test.py`.
3. In the logger, the *Your sensor* reading moves between 4 and 6 m/s, and the plot shows a slow wave. Under the
   reading, the logger shows how many lines arrive per second. With this program it shows about 200 Hz.

If you see the wave, the cable, the wiring and the software all work. The *Simulated* ground truth is not real wind,
so ignore the difference between the two lines in the plot.

## 4. Data format for the demonstration

At the demonstration, the Wind Tunnel Logger reads your wind speed and its uncertainty, and compares the speed with the
tunnel's own reading. Your program on the Pi must send exactly this:

| Item | What to send |
| --- | --- |
| Serial port on the Pi | `/dev/ttyAMA0` (pins 8 and 10) |
| Baud rate | **115200** bits per second, with 8 data bits, no parity and 1 stop bit. This is pyserial's default, so `serial.Serial("/dev/ttyAMA0", 115200)` is enough. |
| Rate | **200 lines per second (200 Hz)** |
| Each line | Your **wind speed** and its **uncertainty**, both in m/s, separated by a comma, then a new line. Use three decimal places for each, for example `5.237,0.084` followed by `\n`. |
| Uncertainty | The standard uncertainty of your wind speed: one standard deviation, in m/s. It is never negative. |
| Nothing else | No units, no names, no time stamps and no spaces. |

> [!IMPORTANT]
> **The Wind Tunnel Logger needs an update for this format.** Version 1.0.1 reads only the last number on each line.
> With the line `5.237,0.084` it takes 0.084 m/s as your wind speed, and it does not save your uncertainty. Use
> version 1.1.0 or newer for this format. The connection test in section 3.4 sends only a speed, so it works with
> version 1.0.1 too.

Some details:

- The logger accepts a line that ends in `\n` or in `\r\n`.
- The logger shows your rate under your reading. It shows the rate in red when it is below about 196 lines per second,
  or when a line is not in this format.
- Lines that start with `#` are ignored by the logger, so you can send a comment such as `# camera started` in this
  way. Any other text counts as a bad line.
- Send exactly two numbers on each line, with the speed first.
- The logger gives each line the time at which the line arrives on the laptop. So send each new value as soon as you
  have it, and do not collect lines to send them later in a group.
- A negative wind speed, for example `-0.012,0.030` when the air is still, is fine. Do not replace it with 0.
  A negative uncertainty is not allowed: the logger counts that line as a bad line.
- How you estimate your uncertainty is part of your design. Explain your method in your report, in the error budget.

## 5. Example programs

Your program on the Pi opens the serial port once, at the start. Then it sends 200 lines per second, each with your
newest wind speed and its uncertainty. Which example fits depends on how often your program has a new wind speed.

### Example A: your program measures 200 times per second

If your program makes a new measurement 200 times per second, send one line after each measurement. In this example
the function `measure_speed()` stands for your own measurement. It returns the wind speed and its uncertainty.

```python
#!/usr/bin/env python3
"""Example A: measure the wind speed and its uncertainty, and send both, 200 times per second."""
import time

import serial

RATE = 200                                       # lines per second


def measure_speed():
    """Stand-in for your own measurement. Return the wind speed and its uncertainty, both in m/s."""
    return 5.0, 0.1


port = serial.Serial("/dev/ttyAMA0", 115200)     # open once, at the start of your program
start = time.monotonic()
n = 0
while True:
    speed, uncertainty = measure_speed()
    port.write(f"{speed:.3f},{uncertainty:.3f}\n".encode())   # speed and uncertainty in m/s, then a new line
    n += 1
    time.sleep(max(0.0, start + n / RATE - time.monotonic()))
```

The `time.sleep(...)` line waits until it is time to send the next line of data. It counts from the start time, so
small delays do not add up, and the program keeps an average rate of exactly 200 lines per second. Stop the program
with Ctrl+C.

### Example B: your camera gives fewer than 200 measurements per second

A camera usually gives fewer than 200 measurements per second, for example 30 or 120. In that case, send the lines
from a second loop that runs at the same time as your camera loop. This second loop is called a *thread*. It sends your
newest wind speed and its uncertainty 200 times per second. Your camera loop only puts each new pair of values in the
variable `latest`.

```python
import threading
import time

import serial

port = serial.Serial("/dev/ttyAMA0", 115200)
latest = (0.0, 0.0)                               # your newest wind speed and its uncertainty, in m/s


def send_200_hz():
    """Send the newest wind speed and its uncertainty 200 times per second, whatever the camera's frame rate is."""
    start = time.monotonic()
    n = 0
    while True:
        speed, uncertainty = latest
        port.write(f"{speed:.3f},{uncertainty:.3f}\n".encode())
        n += 1
        time.sleep(max(0.0, start + n / 200 - time.monotonic()))


threading.Thread(target=send_200_hz, daemon=True).start()

# Your camera loop. Here a stand-in that makes 30 measurements per second for 10 seconds.
for frame in range(300):
    time.sleep(1 / 30)                            # stands for: capture a frame and measure
    speed, uncertainty = 3.0 + frame / 100, 0.1   # stands for: your wind speed and its uncertainty from this frame
    latest = (speed, uncertainty)                 # both at once, so the thread never sends a mixed pair
```

Replace the stand-in loop at the end with your own camera loop. If your camera loop is inside a function, write
`global latest` at the start of that function, so that it changes the same variable that the thread sends. Until
your first measurement, the thread sends `0.000,0.000`. The thread stops when your camera loop ends.

Sending the newest value again and again makes small steps in the plot, one step for each camera frame. Lecture 6
shows a smoother way: interpolate between frames, which delays your output by one frame.

## 6. Checklist for the demonstration

Before the demonstration:

- [ ] You have done sections 2 and 3 with your own Pi and laptop, and you have seen your own program's wind speed
      in the logger with *Ground truth* set to **Simulated (bench test)**.
- [ ] Your program sends 200 lines per second, each with your wind speed and its uncertainty (section 4), and the
      rate under your reading is not red.
- [ ] You use Wind Tunnel Logger 1.1.0 or newer, which reads the uncertainty.
- [ ] If you will have no monitor at the tunnel, you have started your program over SSH or Raspberry Pi Connect.
      Over SSH a program that opens windows (for example with `cv2.imshow`) stops with an error.

At the tunnel:

1. Before you plug in the Pi's power supply, check that the three wires are still firmly on pins 6, 8 and 10, and
   that the red wire is taped and touches nothing. Then plug in the power supply.
2. Plug the cable's USB plug into the laptop. Start the Wind Tunnel Logger and choose the tunnel as *Ground truth*,
   as the logger's instructions say.
3. Start your program on the Pi.
4. In the logger, choose the cable's port under *Your board* and press **Connect**. Check that your reading appears
   and that the rate is about 200 Hz.
5. Follow the logger's steps for the test: zero, start the fan, **Start Logging**, run the test protocol,
   **Stop & Save**.

## 7. Troubleshooting

| Problem | What to do |
| --- | --- |
| `ls -l /dev/ttyAMA0` says *No such file or directory* | The line `dtparam=uart0=on` is missing, or the Pi has not restarted since you added it. Type `grep uart0 /boot/firmware/config.txt` to see whether the line is there. Then do section 3.1 again. |
| Your program says `ModuleNotFoundError: No module named 'serial'` | pyserial comes with Raspberry Pi OS. If it is missing, install it with `sudo apt install -y python3-serial`. Do not use pip. In the `comp0219` environment, the program then finds it too. |
| Your program says *Permission denied* for `/dev/ttyAMA0` | Your user is not in the `dialout` group. Type `sudo usermod -aG dialout $USER`, then log out and log in again. |
| The laptop shows no new port when you plug in the cable | Try another USB port on the laptop. On Windows, wait for the driver to install, or ask a demonstrator. |
| The logger says *NO DATA from your board* | Check that your program is running on the Pi, that the white wire is on pin 8 and the black wire on pin 6, and that you chose the cable's port in the logger. |
| The logger shows strange characters or many bad lines | The baud rates do not match. Use 115200 on the Pi. The logger uses 115200, unless someone changed its advanced settings file (`config.yaml`). |
| The rate under your reading is red | Your program sends fewer than about 196 lines per second, or some lines are not in the format of section 4. Use example A or B in section 5. |
| The logger shows your uncertainty (a small number) as your wind speed | Your logger is version 1.0.1, which reads only the last number of a line. Use version 1.1.0 or newer. |
| The Pi restarts or does not start after you connected the wires | Unplug the Pi's power supply and the cable's USB plug at once, then check the wires. The red wire must not touch any pin. |
