import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#080d13",
        surface: "#0e151e",
        muted: "#8995a5",
        accent: "#b7f36b",
      },
    },
  },
  plugins: [],
};

export default config;
