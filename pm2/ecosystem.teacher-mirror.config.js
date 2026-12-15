// Central box: mirrors the Affine competition's teacher to Hugging Face and keeps its schedule
// (a new head on Mondays and Thursdays). Needs HF_TOKEN with write access to the repo.
const path = require("path");

module.exports = {
  apps: [
    {
      name: "ingot-teacher-mirror",
      cwd: path.resolve(__dirname, ".."),
      script: ".venv/bin/ingot-teacher-mirror",
      interpreter: "none",
      env: { PYTHONUNBUFFERED: "1" },
      autorestart: true,
      max_restarts: 20,
      restart_delay: 5000,
      time: true,
    },
  ],
};
