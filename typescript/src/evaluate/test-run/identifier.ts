const MONTHS = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
];

/**
 * What a run is called on Confident AI when it isn't given a name, such as
 * `Deepeval Run Dec 11 2:05 pm`. Spelled out so the user's locale can't change
 * it.
 */
export function defaultTestRunIdentifier(startedAt: Date): string {
  const hours = startedAt.getHours();
  const minutes = String(startedAt.getMinutes()).padStart(2, "0");
  return (
    `Deepeval Run ${MONTHS[startedAt.getMonth()]} ${startedAt.getDate()} ` +
    `${hours % 12 || 12}:${minutes} ${hours < 12 ? "am" : "pm"}`
  );
}
