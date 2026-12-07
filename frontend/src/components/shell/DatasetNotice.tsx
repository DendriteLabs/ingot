import { useState } from "react";
import page from "../../content/page.json";
import { useFeed } from "../../hooks/useFeed";
import { datasetShort, restartOf } from "../../lib/datasets";
import { fill } from "../../lib/text";
import { Icon } from "../ui/Icon";

const D = page.dataset;
const key = (id: string) => `ingot:dataset-notice:${id}`;
const seen = (id: string) => {
  try {
    return window.localStorage.getItem(key(id)) != null;
  } catch {
    return false;
  }
};

// a line for miners over the dashboard while the newest dataset is one that figures started again on: what changed
// and where the rule is. Dismissed once per dataset and browser
export function DatasetNotice() {
  const { state } = useFeed();
  const dataset = restartOf(state.data?.datasets);
  const [closed, setClosed] = useState<string | null>(null);
  if (!dataset || closed === dataset.id || seen(dataset.id)) return null;
  const dismiss = () => {
    try {
      window.localStorage.setItem(key(dataset.id), "1");
    } catch {
      // without storage the notice is back on the next visit
    }
    setClosed(dataset.id);
  };
  return (
    <aside className="notice" aria-label={dataset.name}>
      <p>
        {fill(D.notice, { name: dataset.name, short: datasetShort(dataset) })}{" "}
        <a className="link" href="#method">
          {D.noticeLink}
        </a>
      </p>
      <button type="button" className="notice-close" aria-label={D.dismiss} onClick={dismiss}>
        <Icon name="close" size={14} />
      </button>
    </aside>
  );
}
