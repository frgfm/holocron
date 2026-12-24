// Serves the docs, their Markdown version and a search endpoint to AI agents
const SITE = "/holocron/";
const MARKDOWN = "text/markdown; charset=utf-8";
const FRONT_MATTER = `---
agent:
  instructions: "Search the Holocron documentation with keywords. Results are Markdown."
  endpoint: "https://docs.fgfm.dev/.well-known/search?q={query}"
  method: "GET"
---

`;

async function search(url, assets) {
  const respond = (body, status = 200) => new Response(body, { status, headers: { "Content-Type": MARKDOWN } });
  const terms = new Set((url.searchParams.get("q") ?? "").slice(0, 200).toLowerCase().match(/[\p{L}\p{N}_]+/gu));
  if (!terms.size) return respond("Add keywords in the `q` query parameter.\n", 400);

  const index = await assets.fetch(new URL(`${SITE}search/search_index.json`, url));
  if (!index.ok) return respond("Search is temporarily unavailable.\n", 503);
  const sections = (await index.json()).docs.map((doc) => ({
    ...doc,
    score: 0,
    lowerTitle: doc.title.toLowerCase(),
    lowerText: doc.text.toLowerCase(),
  }));

  for (const term of terms) {
    const matches = sections.filter((s) => s.lowerTitle.includes(term) || s.lowerText.includes(term));
    // Rare words count more than words found everywhere
    const weight = Math.log(sections.length / matches.length);
    for (const s of matches) s.score += weight * (s.lowerTitle.includes(term) ? 3 : 1);
  }

  const results = sections
    .filter((s) => s.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, 10)
    .map(({ title, location, text }) => {
      const excerpt = text.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim().slice(0, 300);
      return `## [${title}](${new URL(SITE + location, url)})\n\n${excerpt}\n`;
    });
  return respond(`# Search results\n\n${results.join("\n") || "No matching pages.\n"}`);
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/.well-known/search") return search(url, env.ASSETS);

    let response = await env.ASSETS.fetch(request);
    if (!url.pathname.endsWith("/")) return response;

    if (request.headers.get("Accept")?.includes("text/markdown")) {
      const markdown = await env.ASSETS.fetch(new URL("index.md", url));
      if (markdown.ok) {
        response = new Response(FRONT_MATTER + (await markdown.text()), { headers: { "Content-Type": MARKDOWN } });
      }
    }
    response = new Response(response.body, response);
    response.headers.append("Vary", "Accept");
    response.headers.set("Link", `<${SITE}llms.txt>; rel="describedby"; type="text/plain"`);
    return response;
  },
};
