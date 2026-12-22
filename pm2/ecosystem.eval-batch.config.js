// Central box: once a day rents the eval box, has it work the queue empty and removes it.
const path = require("path");

module.exports = {
  apps: [
    {
      name: "ingot-eval-batch",
      cwd: path.resolve(__dirname, ".."),
      script: ".venv/bin/ingot-eval-batch",
      interpreter: "none",
      env: { PYTHONUNBUFFERED: "1" },
      autorestart: true,
      max_restarts: 20,
      restart_delay: 5000,
      time: true,
    },
  ],
};
