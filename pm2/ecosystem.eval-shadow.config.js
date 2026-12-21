const path = require("path");

module.exports = {
  apps: [{
    name: "ingot-eval-shadow",
    cwd: path.resolve(__dirname, ".."),
    script: ".venv/bin/ingot-eval-shadow",
    interpreter: "none",
    restart_delay: 5000,
    time: true,
  }],
};
