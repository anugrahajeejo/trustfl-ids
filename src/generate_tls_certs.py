"""Generate self-signed CA and server TLS certificates for Flower gRPC encryption."""

from datetime import datetime, timedelta, timezone
import ipaddress
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID


ROOT = Path(__file__).resolve().parents[1]
CERTS_DIR = ROOT / "certs"


def _generate_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _write_pem(path: Path, data: bytes, is_private: bool = False):
    path.write_bytes(data)
    if is_private:
        try:
            path.chmod(0o600)
        except OSError:
            pass


def generate_certificates(force: bool = False) -> dict:
    CERTS_DIR.mkdir(parents=True, exist_ok=True)
    ca_cert_path = CERTS_DIR / "ca.crt"
    ca_key_path = CERTS_DIR / "ca.key"
    server_cert_path = CERTS_DIR / "server.crt"
    server_key_path = CERTS_DIR / "server.key"

    if (
        not force
        and ca_cert_path.exists()
        and ca_key_path.exists()
        and server_cert_path.exists()
        and server_key_path.exists()
    ):
        return {
            "ca_cert": str(ca_cert_path),
            "server_cert": str(server_cert_path),
            "server_key": str(server_key_path),
            "reused": True,
        }

    now = datetime.now(timezone.utc)
    ca_key = _generate_key()
    ca_name = x509.Name(
        [
            x509.NameAttribute(NameOID.COUNTRY_NAME, "IN"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "TrustFL-IDS"),
            x509.NameAttribute(NameOID.COMMON_NAME, "TrustFL-IDS Local Root CA"),
        ]
    )
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_encipherment=False,
                content_commitment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .sign(ca_key, hashes.SHA256())
    )

    server_key = _generate_key()
    server_name = x509.Name(
        [
            x509.NameAttribute(NameOID.COUNTRY_NAME, "IN"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "TrustFL-IDS"),
            x509.NameAttribute(NameOID.COMMON_NAME, "localhost"),
        ]
    )
    san = x509.SubjectAlternativeName(
        [
            x509.DNSName("localhost"),
            x509.DNSName("fl-server"),
            x509.DNSName("trustfl-server"),
            x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
            x509.IPAddress(ipaddress.ip_address("0.0.0.0")),
        ]
    )
    server_cert = (
        x509.CertificateBuilder()
        .subject_name(server_name)
        .issuer_name(ca_cert.subject)
        .public_key(server_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(san, critical=False)
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )

    _write_pem(
        ca_key_path,
        ca_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        ),
        is_private=True,
    )
    _write_pem(ca_cert_path, ca_cert.public_bytes(serialization.Encoding.PEM))
    _write_pem(
        server_key_path,
        server_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        ),
        is_private=True,
    )
    _write_pem(server_cert_path, server_cert.public_bytes(serialization.Encoding.PEM))

    return {
        "ca_cert": str(ca_cert_path),
        "server_cert": str(server_cert_path),
        "server_key": str(server_key_path),
        "reused": False,
    }


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Generate TLS certs for Flower gRPC.")
    parser.add_argument("--force", action="store_true", help="Regenerate existing certs.")
    args = parser.parse_args()
    info = generate_certificates(force=args.force)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
