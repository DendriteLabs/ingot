import start from "../../content/start.json";
import type { SectionMeta } from "../shell/Section";

export const meta = (id: string): SectionMeta => start.sections.find((s) => s.id === id)!;
