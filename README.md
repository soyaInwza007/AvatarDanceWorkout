[README.md](https://github.com/user-attachments/files/36377472/README.md)
# Avatar Dance Workout

A webcam dance game for 1-4 players. AI detects each player's arm movements in real time,
and human-like 3D avatars copy them while showing the player's live face.
No controller or wearable sensor is needed.

## Features

- Detects up to 4 players with one webcam (MediaPipe Pose Landmarker)
- 3D coach demonstrates each move: Raise Hands, T Pose, Left Arm Up, Right Arm Up
- Live face, score, accuracy and ranking for every player
- Camera images are processed on your computer and are not saved or uploaded by the game

## How to run

Requires Python 3 and a webcam. A graphics card is recommended.

```
pip install -r requirements.txt
python main.py
```

## Controls

| Key | Action |
|---|---|
| Space | Start / play again |
| 1-4 | Change that player's character (before the game starts) |
| R | Choose players again |
| Q / Esc | Quit |

T Pose is skipped with 3 or more players so that arms do not collide.

## Files

| File | Purpose |
|---|---|
| `main.py` | Main game, scoring and display |
| `pose_detector.py` | Camera and AI pose detection |
| `motion_analyzer.py` | Arm angles and move classification |
| `players.py` | Player tracking and face cropping |
| `avatar_3d.py` | 3D human avatars |
| `workout_timer.py` | Game timer |
| `assets/` | Human 3D models |
| `tools/build_humans.py` | Builds the models from MakeHuman data (not needed to play) |

## Credits

Built with MediaPipe, OpenCV, NumPy and Ursina / Panda3D.
Human models are derived from [MakeHuman](https://github.com/makehumancommunity/makehuman) (CC0 1.0).
Developed with help from AI tools (ChatGPT and Claude).
