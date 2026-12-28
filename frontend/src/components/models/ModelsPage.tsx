import text from "../../content/models.json";
import { ModelCard, type ModelSpec } from "./ModelCard";
import { PixelFunnel } from "./PixelFunnel";

const models = text.models as ModelSpec[];

export function ModelsPage() {
  return (
    <main id="main" className="models">
      <h1 className="sr-only">{text.title}</h1>
      <PixelFunnel />
      <div className="model-gallery">
        {models.map((spec) => <ModelCard key={spec.king} spec={spec} />)}
      </div>
    </main>
  );
}
