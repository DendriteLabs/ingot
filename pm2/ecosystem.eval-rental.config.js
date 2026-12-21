const path = require("path");

module.exports = {
  apps: [{
    name: "ingot-eval-rental",
    cwd: path.resolve(__dirname, ".."),
    script: ".venv/bin/ingot-eval-rental",
    interpreter: "none",
    restart_delay: 5000,
    time: true,
  }],
};
