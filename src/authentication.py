"""
Authentication module for Soil Health ML application.
Handles user registration, login, and session management.
"""

import json
import os
import hashlib
import secrets
from datetime import datetime, timedelta
from typing import Optional, Dict, Tuple


class UserAuthentication:
    """User authentication and session management."""

    def __init__(self, users_file: str = "data/users.json"):
        """
        Initialize authentication system.

        Args:
            users_file: Path to JSON file storing user data
        """
        self.users_file = users_file
        self._ensure_users_file()

    def _ensure_users_file(self):
        """Create users file if it doesn't exist."""
        os.makedirs(os.path.dirname(self.users_file), exist_ok=True)
        if not os.path.exists(self.users_file):
            with open(self.users_file, 'w') as f:
                json.dump({}, f)

    def _load_users(self) -> Dict:
        """Load users from file."""
        try:
            with open(self.users_file, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return {}

    def _save_users(self, users: Dict):
        """Save users to file."""
        with open(self.users_file, 'w') as f:
            json.dump(users, f, indent=2)

    def _hash_password(self, password: str, salt: str = None) -> Tuple[str, str]:
        """
        Hash password using SHA-256 with salt.

        Args:
            password: Plain text password
            salt: Salt for hashing (generated if not provided)

        Returns:
            Tuple of (hashed_password, salt)
        """
        if salt is None:
            salt = secrets.token_hex(32)

        pwd_hash = hashlib.sha256(f"{password}{salt}".encode()).hexdigest()
        return pwd_hash, salt

    def _verify_password(self, password: str, stored_hash: str, salt: str) -> bool:
        """
        Verify password against stored hash.

        Args:
            password: Plain text password to verify
            stored_hash: Stored password hash
            salt: Salt used for hashing

        Returns:
            True if password matches, False otherwise
        """
        pwd_hash, _ = self._hash_password(password, salt)
        return pwd_hash == stored_hash

    def register_user(
        self,
        username: str,
        email: str,
        password: str,
        full_name: str = ""
    ) -> Tuple[bool, str]:
        """
        Register a new user.

        Args:
            username: Unique username
            email: User email address
            password: Plain text password
            full_name: User's full name

        Returns:
            Tuple of (success, message)
        """
        # Validate inputs
        if not username or len(username) < 3:
            return False, "Username must be at least 3 characters long"

        if not email or '@' not in email:
            return False, "Please provide a valid email address"

        if not password or len(password) < 6:
            return False, "Password must be at least 6 characters long"

        # Check if user already exists
        users = self._load_users()

        if username in users:
            return False, "Username already exists"

        # Check if email already exists
        for user_data in users.values():
            if user_data.get('email') == email:
                return False, "Email already registered"

        # Hash password
        pwd_hash, salt = self._hash_password(password)

        # Create user record
        users[username] = {
            'email': email,
            'password_hash': pwd_hash,
            'salt': salt,
            'full_name': full_name,
            'created_at': datetime.now().isoformat(),
            'last_login': None,
            'is_active': True
        }

        # Save users
        self._save_users(users)

        return True, "Account created successfully! Please log in."

    def authenticate_user(
        self,
        username: str,
        password: str
    ) -> Tuple[bool, str, Optional[Dict]]:
        """
        Authenticate user credentials.

        Args:
            username: Username
            password: Plain text password

        Returns:
            Tuple of (success, message, user_data)
        """
        if not username or not password:
            return False, "Please provide username and password", None

        users = self._load_users()

        if username not in users:
            return False, "Invalid username or password", None

        user_data = users[username]

        if not user_data.get('is_active', True):
            return False, "Account is inactive. Please contact support.", None

        # Verify password
        if not self._verify_password(
            password,
            user_data['password_hash'],
            user_data['salt']
        ):
            return False, "Invalid username or password", None

        # Update last login
        user_data['last_login'] = datetime.now().isoformat()
        users[username] = user_data
        self._save_users(users)

        # Return user data (without sensitive info)
        safe_user_data = {
            'username': username,
            'email': user_data['email'],
            'full_name': user_data.get('full_name', ''),
            'created_at': user_data['created_at'],
            'last_login': user_data['last_login']
        }

        return True, "Login successful!", safe_user_data

    def get_user_profile(self, username: str) -> Optional[Dict]:
        """
        Get user profile data.

        Args:
            username: Username

        Returns:
            User profile data or None if not found
        """
        users = self._load_users()

        if username not in users:
            return None

        user_data = users[username]

        return {
            'username': username,
            'email': user_data['email'],
            'full_name': user_data.get('full_name', ''),
            'created_at': user_data['created_at'],
            'last_login': user_data.get('last_login')
        }

    def update_profile(
        self,
        username: str,
        full_name: str = None,
        email: str = None
    ) -> Tuple[bool, str]:
        """
        Update user profile.

        Args:
            username: Username
            full_name: New full name
            email: New email

        Returns:
            Tuple of (success, message)
        """
        users = self._load_users()

        if username not in users:
            return False, "User not found"

        user_data = users[username]

        if full_name is not None:
            user_data['full_name'] = full_name

        if email is not None:
            if '@' not in email:
                return False, "Invalid email address"

            # Check if email already exists for another user
            for uname, udata in users.items():
                if uname != username and udata.get('email') == email:
                    return False, "Email already registered to another account"

            user_data['email'] = email

        users[username] = user_data
        self._save_users(users)

        return True, "Profile updated successfully!"

    def change_password(
        self,
        username: str,
        old_password: str,
        new_password: str
    ) -> Tuple[bool, str]:
        """
        Change user password.

        Args:
            username: Username
            old_password: Current password
            new_password: New password

        Returns:
            Tuple of (success, message)
        """
        users = self._load_users()

        if username not in users:
            return False, "User not found"

        user_data = users[username]

        # Verify old password
        if not self._verify_password(
            old_password,
            user_data['password_hash'],
            user_data['salt']
        ):
            return False, "Current password is incorrect"

        # Validate new password
        if len(new_password) < 6:
            return False, "New password must be at least 6 characters long"

        # Hash new password
        pwd_hash, salt = self._hash_password(new_password)
        user_data['password_hash'] = pwd_hash
        user_data['salt'] = salt

        users[username] = user_data
        self._save_users(users)

        return True, "Password changed successfully!"
