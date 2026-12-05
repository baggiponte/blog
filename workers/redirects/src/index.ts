// The old subdomains, now pages of baggiponte.com. One Worker answers for all of them, so there's a single place
// that knows where the old addresses went.

// The tools still on the blog: their old addresses keep their path under /tools/.
const tools = new Set(["formatter", "preferiresti"]);

export function destination(url: URL): string {
  const blog = "https://baggiponte.com";
  if (url.hostname === "talks.baggiponte.com") {
    // decks, slides and their assets all moved as they were
    return `${blog}/talks${url.pathname}${url.search}`;
  }
  if (url.hostname === "tools.baggiponte.com") {
    const slug = url.pathname.split("/")[1] ?? "";
    if (slug === "") {
      // the subdomain is the quick way to the formatter
      return `${blog}/tools/formatter/`;
    }
    if (tools.has(slug)) {
      return `${blog}/tools${url.pathname}${url.search}`;
    }
    // metronomo, accordatore and anything else: the tools index
    return `${blog}/tools/`;
  }
  return `${blog}${url.pathname}${url.search}`;
}

export default {
  fetch(request: Request): Response {
    return Response.redirect(destination(new URL(request.url)), 301);
  },
};
