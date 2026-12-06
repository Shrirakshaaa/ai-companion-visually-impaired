# Known Faces Directory

Place reference portrait images (`.jpg`, `.jpeg`, `.png`) of familiar individuals here using the person's name as the filename:

```text
data/known_faces/
├── bharati_rathod.jpg
└── friend_name.png
```

## Privacy Note

- By default, `.gitignore` ignores `.pkl` and `.json` face-encoding caches so biometric data is **never committed to GitHub**.
- All face matching runs locally on the Raspberry Pi / host machine without cloud uploads.
