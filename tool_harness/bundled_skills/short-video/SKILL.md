---
name: short-video
description: Make a short animated video (MP4) with text, colours and pictures, vertical or horizontal. Use when the user asks for a video, a reel, an animation or a clip.
metadata:
  isaacli-needs: computer
---

# Short video

The video is one HTML page animated with CSS. A script photographs it frame by frame and makes the MP4.

1. **Write the script first**, before any code: the scenes, what is on the screen in each, and from which second to which second. One idea per scene, 3 to 5 seconds each, few words. Say only what the user told you or what you checked. Never invent a number, a feature or a price.
2. **Copy the example** into your working folder, and change it. It already renders. FOLDER is the folder of this skill, given above.
   `mkdir -p video && cp FOLDER/example.html video/index.html`
   Read it whole before you edit it. Keep its structure: one `.scene` for each scene, with its start and its length.
3. **Look at it before you render it**: this makes one picture for each scene.
   `python3 FOLDER/scripts/render.py video/index.html video/out.mp4 --check`
   It also tells you about text outside the screen, text that never appears and moments with nothing on the screen. Fix what it says, and check again. If you can see images, look at one: `browser_open` with `file://` and the full path of the picture, then `screenshot`.
4. **Render:** the same command without `--check`. It needs `ffmpeg`; install it with `sudo apt-get install -y ffmpeg`.
5. Tell the user where the MP4 is and what the scenes are.

What makes it look good:
- One dark or one light background, one accent colour, one font for titles.
- Titles of 90 px or more on a 1080 px wide screen, and nothing below 40 px.
- Keep text away from the top 250 px and the bottom 350 px of a vertical video: the buttons of the app cover them.
- A scene is never still: something enters in the first half second, and something else moves later.
- The next scene enters while the last one leaves. An empty screen between them looks like a mistake.
- A time in CSS needs its unit: `0.8s`, or `calc(var(--late) * 1s)`. Without it the whole animation is ignored.
- Animate `transform` and `opacity`. Do not use JavaScript, `transition`, or anything downloaded from the internet: they do not follow the clock of the render.
