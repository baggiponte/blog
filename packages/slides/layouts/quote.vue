<script setup lang="ts">
// Centered editorial quote slide with an accent rule and optional attribution.
defineProps<{ author?: string; source?: string }>();
</script>

<template>
  <div class="slidev-layout quote">
    <figure class="quote-frame">
      <blockquote><slot /></blockquote>
      <figcaption v-if="author || source" class="quote-cite">
        <cite v-if="author">{{ author }}</cite>
        <span v-if="author && source" aria-hidden="true"> · </span>
        <span v-if="source">{{ source }}</span>
      </figcaption>
    </figure>
  </div>
</template>
