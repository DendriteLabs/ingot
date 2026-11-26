import page from "../../content/page.json";

export function Footer() {
  return (
    <footer className="foot-band">
      <div className="foot">
        <span>{page.footer}</span>
        <nav aria-label="Community">
          <a href={page.links.huggingface} target="_blank" rel="noopener">
            Hugging Face
          </a>
          <a href={page.links.github} target="_blank" rel="noopener">
            GitHub
          </a>
          <a href={page.links.discord} target="_blank" rel="noopener">
            Discord
          </a>
          <a href={page.links.x} target="_blank" rel="noopener">
            X
          </a>
          <a href={page.links.taomarketcap} target="_blank" rel="noopener">
            taomarketcap
          </a>
          <a href={page.links.llms} title="The whole subnet in one file, for agents">
            llms.txt
          </a>
        </nav>
      </div>
    </footer>
  );
}
