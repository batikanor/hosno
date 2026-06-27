import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Voice profiles",
  description: "Local voice profile controls"
};

export default function RootLayout({
  children
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
