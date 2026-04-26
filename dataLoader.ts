import dotenv from "dotenv";
dotenv.config({ path: ".env" });
import { Pinecone } from "@pinecone-database/pinecone";
import { GoogleGenAI } from "@google/genai";
import { PuppeteerWebBaseLoader } from "@langchain/community/document_loaders/web/puppeteer";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";

const mf_data = [
  "https://groww.in/mutual-funds/amc/hdfc-mutual-funds",
  "https://groww.in/mutual-funds/hdfc-nifty-50-index-fund-direct-growth",
  "https://groww.in/mutual-funds/hdfc-silver-etf-fof-direct-growth",
  "https://groww.in/mutual-funds/hdfc-defence-fund-direct-growth",
  "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
  "https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth",
  "https://groww.in/p/scheme-information-document",
  "https://groww.in/mutual-funds/hdfc-gold-etf-fund-of-fund-direct-plan-growth",
  "https://groww.in/mutual-funds/hdfc-focused-fund-direct-growth",
  "https://www.hdfcfund.com/distributor-corner/faqs"
];

console.log(mf_data.length)

 const ai = new GoogleGenAI({
    apiKey: process.env.GEMINI_API_KEY!,
  });


const splitter = new RecursiveCharacterTextSplitter({
    chunkSize:512,
    chunkOverlap:100
})
  const pc = new Pinecone({
    apiKey: process.env.PINECONE_API_KEY!,
  });


async function embedder(text:string) {
  const ai = new GoogleGenAI({
    apiKey: process.env.GEMINI_API_KEY!,
  });

  const result = await ai.models.embedContent({
    model: "gemini-embedding-001",
    contents: [{text}],
    config: {
      outputDimensionality: 768,
    },
  });

  const vector = result.embeddings?.[0]?.values
  return vector
}


const loadSampleData = async () => {
  const indexInfo = await pc.describeIndex("mutual-fund-faq");
  const index = pc.index("mutual-fund-faq", indexInfo.host);

  for (const url of mf_data) {
    const content = await scrapePage(url);

    const chunks = await splitter.splitText(content);

    for (let i = 0; i < chunks.length; i++) {
      const chunk = chunks[i];

      const vector = await embedder(chunk);

      await index.upsert({
        records: [
          {
            id: `${url}-${i}`, // ✅ FIXED
            values: vector!,
            metadata: {
              text: chunk,
              source:url
            },
          },
        ],
      });

      console.log("Upsert successful!");
      console.log(`${url}-${i}`)
    }
  }
};

const scrapePage = async (url: string) => {
  const loader = new PuppeteerWebBaseLoader(url, {
    launchOptions: {
      headless: true,
    },
    gotoOptions: {
        waitUntil: "networkidle2",
          timeout: 45000,
    },
    evaluate: async (page) => {
      return await page.evaluate(() => document.body.innerHTML);
    },
  });

  const docs = await loader.load();

  const html = docs.map(d => d.pageContent).join("\n");

  // remove script + style first (important)
  const noScripts = html.replace(/<script[^>]*>[\s\S]*?<\/script>/gi, "");
  const noStyles = noScripts.replace(/<style[^>]*>[\s\S]*?<\/style>/gi, "");

  // strip HTML tags
  const textOnly = noStyles.replace(/<[^>]*>/g, " ");

  // normalize whitespace
  return textOnly.replace(/\s+/g, " ").trim();
};

loadSampleData().catch(console.error);