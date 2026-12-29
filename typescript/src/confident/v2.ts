// Helpers for the `/v2` API, which names a resource by its id where the SDK
// takes an alias or a name.

import { Api, Endpoints, HttpMethods } from "@/confident/api";

export interface UserReference {
  id: string;
  email: string;
  name: string | null;
  image: string | null;
}

export interface ApiCall {
  method: HttpMethods;
  endpoint: Endpoints;
  /** Fills in the endpoint's `:placeholders`. */
  path?: Record<string, string>;
  /** Values left `undefined` aren't sent. */
  query?: Record<string, string | number | boolean | Date | undefined>;
  /** `undefined` leaves a field as it is, and `null` clears it. */
  body?: Record<string, unknown>;
  projectId?: string;
}

export async function callApi<T>(
  api: Api,
  { method, endpoint, path = {}, query, body, projectId }: ApiCall,
): Promise<{ data: T; link?: string | null }> {
  const url = endpoint.replace(/:(\w+)/g, (_match, name: string) => {
    // An empty id would reach a different endpoint, such as the whole list.
    if (!path[name]) throw new Error(`'${name}' must not be empty.`);
    return encodeURIComponent(path[name]);
  });
  return api.sendRequest(
    method,
    url,
    body,
    query,
    undefined,
    undefined,
    projectId,
  );
}

/** Print what was done, with where to see it. */
export function reportSuccess(message: string, link?: string | null): void {
  console.log(`✅ ${message}${link ? ` View at: ${link}` : ""}`);
}

interface Lookup {
  endpoint: Endpoints;
  /** The field of the response that holds the list. */
  key: string;
  field: "alias" | "name";
  value: string;
  /** What to call it in an error. */
  resource: string;
  projectId?: string;
}

/**
 * Only an exact match counts: a server that ignores the `alias` filter returns
 * every resource, and a near match would be the wrong one.
 */
export async function resolveId(
  api: Api,
  { endpoint, key, field, value, resource, projectId }: Lookup,
): Promise<string> {
  const { data } = await callApi<
    Record<string, ({ id: string } & Record<string, unknown>)[] | undefined>
  >(api, {
    method: HttpMethods.GET,
    endpoint,
    query: field === "alias" ? { alias: value } : undefined,
    projectId,
  });
  const match = data[key]?.find((candidate) => candidate[field] === value);
  if (!match)
    throw new Error(
      `No ${resource} with ${field} '${value}' exists in your project.`,
    );
  return match.id;
}
