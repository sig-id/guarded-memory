{
  description = "Development shells for guarded-memory";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { nixpkgs, rust-overlay, ... }: {
    devShells = nixpkgs.lib.genAttrs [
      "x86_64-linux"
      "aarch64-linux"
      "x86_64-darwin"
      "aarch64-darwin"
    ] (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          overlays = [ rust-overlay.overlays.default ];
        };
      in {
        default = pkgs.mkShell {
          packages = [ pkgs.rust-bin.stable."1.100.0".default pkgs.cargo-nextest ];
        };

        msrv = pkgs.mkShell {
          packages = [ pkgs.rust-bin.stable."1.85.0".minimal ];
        };

        miri = pkgs.mkShell {
          packages = [
            (pkgs.rust-bin.nightly."2026-11-15".minimal.override {
              extensions = [ "miri" "rust-src" ];
            })
          ];
        };
      });
  };
}
