import tokens from "@baggiponte/design/tokens.json" with { type: "json" };
import type { APIRoute, InferGetStaticPropsType } from "astro";

import { getPostPaths } from "../../lib/posts.ts";
import { displayFonts, renderPreview } from "../../plugins/preview/preview.ts";

export const getStaticPaths = getPostPaths;
type Props = InferGetStaticPropsType<typeof getStaticPaths>;

// The light theme's colours, so the previews follow when the site's palette changes.
const palette = tokens.color.light;
const fonts = await displayFonts();

export const GET: APIRoute<Props> = async ({ props }) =>
  new Response(new Uint8Array(await renderPreview(props.post.data.title, palette, fonts)), {
    headers: { "Content-Type": "image/png" },
  });
