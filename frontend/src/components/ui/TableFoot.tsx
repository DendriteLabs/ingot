export function TableFoot({
  shown,
  matched,
  total,
  more,
  note,
}: {
  shown: number;
  matched: number;
  total: number;
  more: (() => void) | null;
  note?: string;
}) {
  return (
    <div className="table-foot">
      <span>
        {shown} of {matched}
        {matched !== total ? ` · filtered from ${total}` : ""}
        {note ? ` · ${note}` : ""}
      </span>
      {more ? (
        <button type="button" className="btn small" onClick={more}>
          Show more
        </button>
      ) : null}
    </div>
  );
}
