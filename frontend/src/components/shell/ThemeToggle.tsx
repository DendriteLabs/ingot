import { useTheme } from "../../hooks/useTheme";
import { Icon } from "../ui/Icon";

// the icon shows the theme a click switches to
export function ThemeToggle() {
  const { theme, toggle } = useTheme();
  const label = `Switch to ${theme === "dark" ? "light" : "dark"} theme`;
  return (
    <button type="button" className="icon-btn" onClick={toggle} aria-label={label} title={label}>
      <Icon name={theme === "dark" ? "sun" : "moon"} size={14} />
    </button>
  );
}
