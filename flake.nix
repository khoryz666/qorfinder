{
  description = "qorfinder dev shell: Rust, Node.js, Tesseract and the Python scoring packages";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { nixpkgs, rust-overlay, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        overlays = [ rust-overlay.overlays.default ];
      };

      # Not in nixpkgs. Needs ir_datasets (also not there) only for a loader
      # that scripts/score.py never calls and stubs out.
      ranx = ps: ps.buildPythonPackage rec {
        pname = "ranx";
        version = "0.3.21";
        pyproject = true;
        src = pkgs.fetchPypi {
          inherit pname version;
          hash = "sha256-ou3qlZOo8cnZtyb40oFjT3bxLylPI+5LityRPJZLjhQ=";
        };
        build-system = [ ps.setuptools ];
        pythonRemoveDeps = [ "ir_datasets" ];
        dependencies = with ps; [
          cbor2 fastparquet lz4 numba numpy orjson pandas pyyaml
          requests rich scipy seaborn tabulate tqdm
        ];
      };
    in
    {
      devShells.${system} = {
        default = pkgs.mkShell {
          packages = [
            # Pinned in rust-toolchain.toml, which rustup on Windows reads too.
            (pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml)
            pkgs.nodejs_24
            (pkgs.tesseract.override { enableLanguages = [ "eng" ]; }) # OCR
            (pkgs.python3.withPackages (ps: [ (ranx ps) ps.scipy ps.python-lsp-server ]))
          ];
        };

        # Fine-tuning and reference vectors only; apart for PyTorch's size.
        reference = pkgs.mkShell {
          packages = [
            (pkgs.python3.withPackages (ps: [ ps.torch ps.transformers ps.sentence-transformers ]))
          ];
        };
      };
    };
}
